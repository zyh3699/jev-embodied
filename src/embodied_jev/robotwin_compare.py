"""Paired native RoboTwin action-chunk evaluation. All model waits are measured."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
import time

import httpx

from .evaluation import Worker
from .adaptive_policy import VisionGateClient, compact_gate_state, gate_decision, sparse_gate_due
from .robotwin_protocol import action_chunk, fingerprint, gate_state, image_bytes, montage, sampling_seed, CAMERAS
from .robotwin_scale import random_replan, RANDOM_REPLAN_PROBABILITY, compact_row
from .robotwin_checkpoint import CHECKPOINT_MODE, load_reference_cases

LEGACY_MODES = ("pi05-short", "pi05-native", "pi05-decider-compact", "pi05-decider-sparse")
MODES = (*LEGACY_MODES, "pi05-random-sparse", CHECKPOINT_MODE)
TASKS = ("open_microwave", "open_laptop", "handover_block", "lift_pot", "stack_bowls_three", "put_bottles_dustbin")


def write(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def worker(args, log):
    return Worker(args.worker_python, log, script=Path(__file__).with_name("robotwin_worker.py"))


def prepare_cases(args, output):
    if getattr(args, "cases_manifest", None):
        cases = load_reference_cases(args.cases_manifest, args.cases_manifest_sha256,
                                     args.tasks, args.seeds_per_task, args.task_config)
        write(output / "case-preparation.json", {
            "selection": "frozen reference scenes; no repeated expert feasibility search",
            "cases_manifest_sha256": args.cases_manifest_sha256, "cases": cases,
            "requested_tasks": args.tasks, "seeds_per_task": args.seeds_per_task})
        print(json.dumps({"frozen_reference_cases": len(cases), "expert_search_skipped": True}), flush=True)
        return cases
    attempts, cases, incomplete = [], [], []
    for task in args.tasks:
        accepted = 0
        for seed in range(args.seed_start, args.seed_start + args.seed_budget):
            env = worker(args, output / f"prepare-{task}-{seed}.log")
            record = {"task": task, "seed": seed, "task_config": getattr(args, "task_config", "demo_clean")}
            try:
                result = env.request({"command": "prepare", "case": record}, timeout=600)
                record.update(eligible=result["eligible"], prompt=result["prompt"])
                if record["eligible"]:
                    cases.append({"id": f"{task}-{seed}", "task": task, "seed": seed, "prompt": result["prompt"],
                                  "task_config": getattr(args, "task_config", "demo_clean")})
                    accepted += 1
            except Exception as exc:
                record.update(eligible=False, error=f"{type(exc).__name__}: {exc}")
            finally:
                env.close()
            attempts.append(record)
            write(output / "case-preparation.json", {"selection": "official expert feasibility before any model rollout", "attempts": attempts, "cases": cases,
                  "requested_tasks": args.tasks, "seeds_per_task": args.seeds_per_task, "incomplete_tasks": incomplete})
            print(json.dumps({"prepare": record}), flush=True)
            if accepted == args.seeds_per_task:
                break
        if accepted != args.seeds_per_task:
            incomplete.append({"task": task, "accepted": accepted, "requested": args.seeds_per_task})
            write(output / "case-preparation.json", {"selection": "official expert feasibility before any model rollout", "attempts": attempts, "cases": cases,
                  "requested_tasks": args.tasks, "seeds_per_task": args.seeds_per_task, "incomplete_tasks": incomplete})
            if not getattr(args, "continue_preparation_errors", False):
                raise RuntimeError(f"Not enough expert-feasible seeds for {task}; see case-preparation.json")
    return cases


def frame_image(observation):
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (576, 216), "#101820")
    for index, camera in enumerate(CAMERAS):
        image = Image.open(io.BytesIO(image_bytes(observation["images"][camera]))).convert("RGB")
        canvas.paste(image.resize((192, 192)), (index * 192, 24))
        ImageDraw.Draw(canvas).text((index * 192 + 3, 4), camera, fill="white")
    return canvas


def save_media(frames, directory):
    import imageio_ffmpeg
    if not frames:
        return
    images = [frame_image(obs) for obs in frames]
    images[0].save(directory / "rollout.gif", save_all=True, append_images=images[1:], loop=0, duration=333, optimize=False)
    encoder = imageio_ffmpeg.write_frames(str(directory / "rollout.mp4"), images[0].size, fps=3, codec="libx264", macro_block_size=1)
    encoder.send(None)
    try:
        for image in images:
            encoder.send(image.tobytes())
    finally:
        encoder.close()


def infer(client, observation, seed=0):
    started = time.perf_counter()
    response = client.post("/infer", json={**observation, "sampling_seed": seed})
    response.raise_for_status()
    return response.json(), time.perf_counter() - started


def episode(args, case, mode, directory, expected=None):
    directory.mkdir()
    record = {"id": case["id"], "case": case, "mode": mode, "success": None,
              "status": "setup_error", "steps": 0, "vla_calls": 0, "gate_calls": 0,
              "gate_errors": [], "vla_seconds": [], "gate_seconds": [], "reused_steps": 0,
              "unaudited_reused_steps": 0, "events": [], "protocol": "robotwin2-native-joint-lockstep-v1"}
    env = worker(args, directory / "worker.log")
    client = httpx.Client(base_url=args.pi05_url, timeout=600, trust_env=False)
    gate = VisionGateClient(args.gate_url, timeout=60)
    frames = []
    transitions = None
    started = time.perf_counter()
    rollout_started = None
    try:
        result = env.request({"command": "reset", "case": case}, timeout=600)
        current, info = result["observation"], result["robot_info"]
        identity = fingerprint(current)
        record["initial_fingerprint"] = identity
        record["robot_info"] = info
        record["render_device"] = result.get("render_device")
        expected = expected or case.get("expected_initial_fingerprint")
        if expected is not None and identity != expected:
            raise ValueError("Paired state/prompt/image fingerprint mismatch")
        if result["success"]:
            raise ValueError("Task already successful before any action")
        native_limit = result.get("step_limit")
        max_steps = args.max_steps or native_limit
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("Expected a positive official step limit")
        record.update(native_step_limit=native_limit, max_steps=max_steps)
        if mode == CHECKPOINT_MODE:
            if "checkpoint_steps" not in case or native_limit != case["native_step_limit"]:
                raise ValueError("Missing reference checkpoints or official step-limit mismatch")
            record.update(reference_checkpoint_steps=case["checkpoint_steps"],
                          reference_rollout_steps=case["reference_steps"],
                          executed_reference_checkpoints=[])
        metadata = client.get("/health").json()
        record["policy_runtime"] = metadata
        if "decider" in mode:
            record["gate_runtime"] = gate.health()
        dimension = metadata["dimension"]
        if dimension != result["dimension"]:
            raise ValueError("Policy/simulator action contract mismatch")
        # Cold model compilation is recorded separately, not charged to one mode.
        if args.warmup:
            warmup = []
            for warmup_index in range(3):
                value, elapsed = infer(client, current, sampling_seed(case["id"] + ":warmup", warmup_index))
                warmup.append({"seconds": elapsed, "horizon": len(value["actions"])})
            image = montage(current, current)
            state = compact_gate_state(gate_state(current, current, value["actions"], 0, args.prefix, [], info))
            if "decider" in mode:
                for _ in range(3):
                    gate.choose(state, image)
            write(directory / "warmup.json", {"vla": warmup, "scope": "unscored, no simulator step"})
        actions, cursor, reference, recent = [], 0, None, []
        opportunities, gate_faulted = 0, False
        record.update(success=False, status="step_budget")
        frames.append(current)
        rollout_started = time.perf_counter()
        transitions = (directory / "transitions.jsonl").open("x")
        while record["steps"] < max_steps:
            if time.perf_counter() - rollout_started >= args.episode_timeout:
                record["status"] = "time_budget"
                break
            refresh, reason = cursor >= len(actions), "queue_exhausted"
            reused, audited = False, False
            event = {"step": record["steps"], "prediction_age": cursor}
            if mode == CHECKPOINT_MODE:
                checkpoint = record["steps"] in case["checkpoint_steps"]
                event["reference_checkpoint"] = checkpoint
                if checkpoint:
                    reason = "reference_checkpoint_and_queue_exhausted" if refresh else "reference_checkpoint_replan"
                    refresh = True
                    record["executed_reference_checkpoints"].append(record["steps"])
            if not refresh:
                if mode == "pi05-short" or gate_faulted:
                    refresh, reason = True, "short_prefix" if not gate_faulted else "gate_fault_short_fallback"
                elif mode == "pi05-native":
                    reason, reused = "native_remaining", True
                elif mode == CHECKPOINT_MODE:
                    reason, reused = "reference_between_checkpoints", True
                elif mode == "pi05-random-sparse":
                    due = sparse_gate_due(opportunities, args.sparse_interval)
                    opportunity = opportunities
                    opportunities += 1
                    if due:
                        probability = getattr(args, "random_replan_probability", RANDOM_REPLAN_PROBABILITY)
                        refresh = random_replan(case["id"], opportunity, probability)
                        event["random_control"] = {"opportunity": opportunity, "probability": probability}
                        reason, reused = ("random_replan", False) if refresh else ("random_continue", True)
                    else:
                        reason, reused = "random_unreviewed_continue", True
                else:
                    due = mode != "pi05-decider-sparse" or sparse_gate_due(opportunities, args.sparse_interval)
                    opportunities += 1
                    if not due:
                        reason, reused = "sparse_unreviewed_continue", True
                    else:
                        audited = True
                        record["gate_calls"] += 1
                        tick = time.perf_counter()
                        try:
                            state = compact_gate_state(gate_state(reference, current, actions, cursor, args.prefix, recent, info))
                            event["gate_evidence"] = state
                            answer = gate.choose(state, montage(reference, current))
                            refresh = gate_decision(answer, args.continue_threshold, args.evidence_threshold) != "continue"
                            reused, reason = not refresh, "gate_replan" if refresh else "gate_continue"
                            event["answer"] = answer
                        except Exception as exc:
                            refresh, gate_faulted, reason = True, True, "gate_error_replan"
                            record["gate_errors"].append(str(exc))
                        finally:
                            record["gate_seconds"].append(time.perf_counter() - tick)
            if refresh:
                noise_seed = sampling_seed(case["id"], record["vla_calls"])
                value, elapsed = infer(client, current, noise_seed)
                actions = action_chunk(value["actions"], dimension)
                cursor, reference, recent = 0, current, []
                record["vla_calls"] += 1
                record["vla_seconds"].append(elapsed)
                event["native_horizon"] = len(actions)
                event["new_prediction"] = {"sampling_seed": noise_seed, "actions": actions}
            # Poll observation every 10 native control actions for all modes;
            # full-native keeps executing the original queue without gate calls.
            prefix = min(args.prefix, len(actions) - cursor, max_steps - record["steps"])
            for index in range(prefix):
                action = actions[cursor]
                before = current["state"]
                result = env.request({"command": "step", "action": action,
                                      "capture": index + 1 == prefix or (record["steps"] + 1) % 10 == 0}, timeout=180)
                current = result["observation"]
                recent.append({"action": action, "state_delta": [b - a for a, b in zip(before, current["state"])]})
                transitions.write(json.dumps({"step": record["steps"] + 1, "before_state": before, "action": action,
                                              "after_state": current["state"]}, allow_nan=False) + "\n")
                cursor += 1
                record["steps"] += 1
                if reused:
                    record["reused_steps"] += 1
                    if mode == "pi05-decider-sparse" and not audited:
                        record["unaudited_reused_steps"] += 1
                if "images" in current and (record["steps"] % 10 == 0 or result["terminal"]):
                    frames.append(current)
                if result["terminal"]:
                    record.update(success=result["success"], status="success" if result["success"] else "native_step_budget")
                    break
            event.update(reason=reason, wall_seconds=time.perf_counter() - rollout_started)
            record["events"].append(event)
            if result["terminal"]:
                break
        record["rollout_seconds"] = time.perf_counter() - rollout_started
        if mode == CHECKPOINT_MODE:
            record["steps_after_reference_end"] = max(0, record["steps"] - case["reference_steps"])
    except Exception as exc:
        record.update(status="setup_error" if rollout_started is None else "runtime_error", error=f"{type(exc).__name__}: {exc}")
        if rollout_started is not None:
            record["rollout_seconds"] = time.perf_counter() - rollout_started
    finally:
        record["wall_seconds"] = time.perf_counter() - started
        env.close()
        client.close()
        gate.close()
        if transitions:
            transitions.close()
        write(directory / "result.json", record)
        save_media(frames, directory)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker-python", required=True)
    p.add_argument("--pi05-url", default="http://127.0.0.1:8025")
    p.add_argument("--gate-url", default="http://127.0.0.1:8026")
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(LEGACY_MODES))
    p.add_argument("--seeds-per-task", type=int, default=5)
    p.add_argument("--seed-start", type=int, default=7)
    p.add_argument("--seed-budget", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--episode-timeout", type=int, default=1800)
    p.add_argument("--prefix", type=int, default=10)
    p.add_argument("--sparse-interval", type=int, default=8)
    p.add_argument("--continue-threshold", type=float, default=.55)
    p.add_argument("--evidence-threshold", type=float, default=.65)
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--require-gate-success", action="store_true")
    p.add_argument("--random-replan-probability", type=float, default=RANDOM_REPLAN_PROBABILITY)
    p.add_argument("--task-config", choices=("demo_clean", "demo_randomized"), default="demo_clean")
    p.add_argument("--stable-case-order", action="store_true")
    p.add_argument("--compact-report", action="store_true")
    p.add_argument("--continue-preparation-errors", action="store_true")
    p.add_argument("--continue-runtime-errors", action="store_true")
    p.add_argument("--cases-manifest", type=Path)
    p.add_argument("--cases-manifest-sha256")
    args = p.parse_args()
    if CHECKPOINT_MODE in args.modes and (not args.cases_manifest or not args.cases_manifest_sha256):
        p.error("Checkpoint replay requires a pinned reference case/checkpoint manifest")
    if args.prefix != 10:
        p.error("This frozen protocol uses 10-step prefixes and matched capture intervals")
    import re
    if len(set(args.tasks)) != len(args.tasks) or not all(re.fullmatch(r"[a-z][a-z0-9_]{0,70}", t) for t in args.tasks):
        p.error("Expected unique safe task identifiers")
    if (args.max_steps < 0 or args.seeds_per_task <= 0 or args.seed_budget < args.seeds_per_task
            or args.sparse_interval < 1 or not 0 <= args.random_replan_probability <= 1):
        p.error("Invalid episode budget or schedule")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = prepare_cases(args, args.output)
    rows = []
    for index, case in enumerate(cases):
        order = list(args.modes)
        random.Random(sampling_seed(case["id"] + ":mode-order", 0) if args.stable_case_order else index + 71).shuffle(order)
        expected = case.get("expected_initial_fingerprint")
        for mode in order:
            row = episode(args, case, mode, args.output / f"{case['id']}--{mode}", expected=expected)
            expected = expected or row.get("initial_fingerprint")
            rows.append(compact_row(row) if args.compact_report else row)
            summary = {m: {"n": len(group := [r for r in rows if r["mode"] == m]),
                           "successes": sum(r["success"] is True for r in group),
                           "errors": sum(r["status"] in ("setup_error", "runtime_error") for r in group),
                           "mean_wall_seconds": statistics.mean(r["wall_seconds"] for r in group) if group else None,
                           "mean_rollout_seconds": statistics.mean(r["rollout_seconds"] for r in group if "rollout_seconds" in r) if any("rollout_seconds" in r for r in group) else None,
                           "vla_calls": sum(r["vla_calls"] for r in group), "gate_calls": sum(r["gate_calls"] for r in group),
                           "gate_errors": sum(len(r["gate_errors"]) for r in group)} for m in args.modes}
            write(args.output / "report.json", {"protocol": "robotwin2-native-joint-lockstep-v1", "rows": rows,
                  "summary": summary, "planned": len(args.tasks) * args.seeds_per_task * len(args.modes), "case_order": cases,
                  "requested_tasks": args.tasks, "seeds_per_task": args.seeds_per_task,
                  "cases_manifest_sha256": args.cases_manifest_sha256,
                  "complete": len(rows) == len(args.tasks) * args.seeds_per_task * len(args.modes) and not any(r["status"] in ("setup_error", "runtime_error") for r in rows),
                  "schedule": {"prefix": args.prefix, "sparse_interval": args.sparse_interval,
                               "continue_threshold": args.continue_threshold, "evidence_threshold": args.evidence_threshold,
                               "random_replan_probability": args.random_replan_probability, "seed_start": args.seed_start,
                               "random_probability_source": "41 replans / 145 sparse gate requests in frozen six-task development run"},
                  "all_gate_requests_valid": not any(r["gate_errors"] for r in rows),
                  "scope": "same frozen cotrained VLA; not unseen-task training generalization or hardware edge latency"})
            print(json.dumps({"case": case["id"], "mode": mode, "status": row["status"], "steps": row["steps"]}), flush=True)
            if row["status"] in ("setup_error", "runtime_error") and not args.continue_runtime_errors:
                raise RuntimeError(f"Interface/runtime error; stopping instead of reporting a policy failure: {row.get('error')}")
            if args.require_gate_success and row["gate_errors"]:
                raise RuntimeError("Gate errors during interface smoke; see report.json")
    if len(cases) != len(args.tasks) * args.seeds_per_task:
        raise RuntimeError("Incomplete official scene preparation; partial paired results retained, requested denominator unchanged")
    if args.continue_runtime_errors and any(r["status"] in ("setup_error", "runtime_error") or r["gate_errors"] for r in rows):
        raise RuntimeError("Interface/gate errors recorded; unaffected scenes completed and partial results retained")


if __name__ == "__main__":
    main()
