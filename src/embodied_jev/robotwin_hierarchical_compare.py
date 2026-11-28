"""CPU-testable sequential I/B/S experiment; real execution needs the pinned runtime.

This is frozen-weight mechanism exploration, not a trained contribution or a
same-physical-state counterfactual collector. No action values are modified.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import httpx

from .robotwin_compare import prepare_cases, save_media, worker, write
from .robotwin_mechanism import decision as flat_decision
from .robotwin_mechanism_compare import infer, evidence, archive_case, paired_comparison
from .robotwin_protocol import action_chunk, fingerprint, montage
from .robotwin_scale import compact_row, merge_reports
from .robotwin_hierarchical import (
    MODE_SPECS, STAGE_OPTIONS, PROTOCOL, CONTRASTS, HierarchicalGateClient,
    resolve_stage, uniform_choice, next_check, noise_seed, NOISE_SCHEMA,
)

SCORING_ERRORS = {"setup_error", "runtime_error"}


def stage_evidence(reference, current, actions, cursor, recent, info, step, solver_steps,
                   *, selected_replan=None, queue_source=None):
    state = evidence(reference, current, actions, cursor, recent, info, step, solver_steps)
    if selected_replan is not None:
        state["selected_replan"] = bool(selected_replan)
        state["selected_solver_steps"] = solver_steps
    if queue_source is not None:
        state["queue_source"] = queue_source
    return state


def _stage(gate, stage, state, image, record, event, directory, case_id, step, random_route=False):
    """Persist exact decision inputs, not reconstructed video thumbnails."""
    folder = directory / "decision-inputs"
    folder.mkdir(exist_ok=True)
    name = f"{step:06d}-{stage}.png"
    (folder / name).write_bytes(image)
    item = {"stage": stage, "input": state, "image_file": "decision-inputs/" + name,
            "image_sha256": hashlib.sha256(image).hexdigest(), "forced": False}
    event["stages"].append(item)
    started = time.perf_counter()
    try:
        if random_route:
            choice = uniform_choice(case_id, step, stage)
            item["output"] = {"source": "preregistered_uniform", "stage": stage,
                              "draw_probabilities": choice["draw_probabilities"]}
        else:
            record["gate_calls"] += 1
            record["stage_calls"][stage] += 1
            answer = gate.choose_stage(stage, state, image)
            item["output"] = answer
            choice = resolve_stage(stage, answer)
        item.update(choice)
        if choice["fallback"]:
            record["fallback_counts"][stage] += 1
        return choice
    except Exception as exc:
        item["error"] = f"{type(exc).__name__}: {exc}"
        record["gate_errors"].append(item["error"])
        raise
    finally:
        elapsed = time.perf_counter() - started
        item["latency_seconds"] = elapsed
        record["stage_seconds"][stage].append(elapsed)
        if not random_route:
            record["gate_seconds"].append(elapsed)


def episode(args, case, mode, directory, expected=None):
    if mode not in MODE_SPECS:
        raise ValueError("Unknown hierarchical mode")
    directory = Path(directory)
    directory.mkdir()
    spec = MODE_SPECS[mode]
    record = {"id": case["id"], "case": case, "mode": mode, "protocol": PROTOCOL,
              "success": None, "status": "setup_error", "steps": 0, "vla_calls": 0,
              "gate_calls": 0, "gate_errors": [], "events": [], "vla_seconds": [],
              "gate_seconds": [], "model_reported_seconds": [], "solver_steps_per_call": [],
              "jev_check_steps": [], "chosen_check_intervals": [], "reused_steps": 0,
              "stage_calls": {s: 0 for s in STAGE_OPTIONS},
              "stage_seconds": {s: [] for s in STAGE_OPTIONS},
              "fallback_counts": {s: 0 for s in STAGE_OPTIONS}, "forced_replans": 0,
              "noise_schema": NOISE_SCHEMA, "score_semantics": "categorical model scores, not success probabilities",
              "current_training": "Frozen weights; no fine-tuning or policy optimization performed"}
    env = worker(args, directory / "worker.log")
    client = httpx.Client(base_url=args.pi05_url, timeout=600, trust_env=False)
    gate = HierarchicalGateClient(args.gate_url, timeout=120)
    frames, transitions = [], None
    started, rollout_started = time.perf_counter(), None
    try:
        initial = env.request({"command": "reset", "case": case}, timeout=600)
        current, info = initial["observation"], initial["robot_info"]
        identity = fingerprint(current)
        record.update(initial_fingerprint=identity, robot_info=info, render_device=initial.get("render_device"))
        if expected is not None and identity != expected:
            raise ValueError("Paired initial fingerprint mismatch")
        if initial["success"]:
            raise ValueError("Episode already successful before action")
        max_steps = args.max_steps or initial.get("step_limit")
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("Positive native control-step budget required")
        metadata = client.get("/health").json()
        record.update(policy_runtime=metadata, gate_runtime=gate.health(), max_steps=max_steps,
                      native_step_limit=initial.get("step_limit"))
        if initial["dimension"] != 14 or metadata.get("dimension") != 14 or metadata.get("native_horizon") != 50:
            raise ValueError("Expected unchanged Aloha 14D/H=50 contract")
        if args.warmup:
            warm = {"scope": "unscored; identical for every arm; no robot action", "vla": [], "gate": []}
            for budget in (5, 10):
                for repeat in range(2):
                    value, elapsed = infer(client, current, noise_seed(case["id"] + ":warmup", repeat), budget)
                    warm["vla"].append({"num_steps": budget, "seconds": elapsed})
            for stage in STAGE_OPTIONS:
                state = stage_evidence(current, current, value["actions"], 0, [], info, 0, 10,
                                       selected_replan=True if stage != "I" else None,
                                       queue_source="new_prediction" if stage == "S" else None)
                tick = time.perf_counter()
                resolve_stage(stage, gate.choose_stage(stage, state, montage(current, current)))
                warm["gate"].append({"stage": stage, "seconds": time.perf_counter() - tick})
            state = evidence(current, current, value["actions"], 0, [], info, 0, 10)
            tick = time.perf_counter()
            flat_decision("jev-joint", gate.choose_flat(state, montage(current, current)))
            warm["gate"].append({"stage": "flat", "seconds": time.perf_counter() - tick})
            write(directory / "warmup.json", warm)
        actions, cursor, reference, recent = [], 0, current, []
        budget, actual_budget = 10, 10
        due = None if spec.route == "native" else 0
        record.update(success=False, status="step_budget")
        frames.append(current)
        transitions = (directory / "transitions.jsonl").open("x")
        rollout_started = time.perf_counter()
        while record["steps"] < max_steps:
            if time.perf_counter() - rollout_started >= args.episode_timeout:
                record["status"] = "time_budget"
                break
            step = record["steps"]
            empty = cursor >= len(actions)
            scheduled = due is not None and step >= due
            event = {"step": step, "check_due": due, "scheduled_check": scheduled,
                     "queue_empty": empty, "queue_forced": empty, "stages": [], "skipped_stages": [],
                     "prediction_age": cursor, "cached_solver_steps": budget}
            record["events"].append(event)
            refresh, interval, abstain = empty, spec.interval, False
            if empty:
                record["forced_replans"] += 1
                event["intervention_source"] = "queue_exhaustion"
                event["skipped_stages"].append({"stage": "I", "reason": "empty_queue_forces_replan"})
            if scheduled:
                record["jev_check_steps"].append(step)
                if spec.route == "fixed":
                    refresh = True
                    event["intervention_source"] = "fixed_schedule"
                elif spec.route == "flat":
                    state = evidence(reference, current, actions, cursor, recent, info, step, actual_budget)
                    image = montage(reference, current)
                    folder = directory / "decision-inputs"
                    folder.mkdir(exist_ok=True)
                    image_file = f"decision-inputs/{step:06d}-flat.png"
                    (directory / image_file).write_bytes(image)
                    item = {"stage": "flat", "input": state, "image_file": image_file,
                            "image_sha256": hashlib.sha256(image).hexdigest(),
                            "conditioning": "legacy parallel slots before any new queue; binary 10/40,5/10"}
                    event["stages"].append(item)
                    tick = time.perf_counter()
                    record["gate_calls"] += 1
                    try:
                        answer = gate.choose_flat(state, image)
                        item["output"] = answer
                        choice = flat_decision("jev-joint", answer, queue_empty=empty,
                                               continue_threshold=args.continue_threshold,
                                               evidence_threshold=args.evidence_threshold)
                    except Exception as exc:
                        record["gate_errors"].append(f"{type(exc).__name__}: {exc}")
                        raise
                    finally:
                        item["latency_seconds"] = time.perf_counter() - tick
                        record["gate_seconds"].append(item["latency_seconds"])
                    refresh, budget, interval = choice.replan, choice.solver_steps, choice.interval
                    event["gate_replan"] = choice.gate_replan
                    event["intervention_source"] = "legacy_flat"
                elif spec.route in {"hier", "random"} and not empty:
                    state = stage_evidence(reference, current, actions, cursor, recent, info, step, actual_budget)
                    choice = _stage(gate, "I", state, montage(reference, current), record, event,
                                    directory, case["id"], step, spec.route == "random")
                    refresh = choice["effective_choice"] == "replan"
                    abstain = choice["fallback"]
                    event["intervention_source"] = choice["selection_source"]
                    event["gate_replan"] = refresh
                    if abstain:
                        interval = 10
                        event["skipped_stages"].extend([
                            {"stage": "B", "reason": "I_abstention_preserves_queue"},
                            {"stage": "S", "reason": "I_abstention_fixes_check10"}])
            if refresh:
                if spec.choose_budget and spec.route in {"hier", "random"}:
                    state = stage_evidence(reference, current, actions, cursor, recent, info, step, actual_budget,
                                           selected_replan=True, queue_source="existing_prediction")
                    choice = _stage(gate, "B", state, montage(reference, current), record, event,
                                    directory, case["id"], step, spec.route == "random")
                    budget = int(choice["effective_choice"].split("_")[1])
                elif spec.route != "flat":
                    budget = 10
                    event["skipped_stages"].append({"stage": "B", "reason": "fixed_k10_ablation"})
                seed = noise_seed(case["id"], step)
                value, elapsed = infer(client, current, seed, budget)
                actions = action_chunk(value["actions"], 14)
                actual_budget = budget
                cursor, reference, recent = 0, current, []
                record["vla_calls"] += 1
                record["vla_seconds"].append(elapsed)
                record["solver_steps_per_call"].append(budget)
                record["model_reported_seconds"].append(value.get("model_seconds"))
                event["new_prediction"] = {"sampling_seed": seed, "num_steps": budget, "actions": actions,
                                           "noise_initialization": "fresh Gaussian with common case/control-step seed; no intermediate continuation"}
            elif scheduled and not abstain:
                event["skipped_stages"].append({"stage": "B", "reason": "continue_uses_existing_queue"})
            if scheduled:
                if spec.choose_schedule and spec.route in {"hier", "random"} and not abstain:
                    state = stage_evidence(reference, current, actions, cursor, recent, info, step, actual_budget,
                                           selected_replan=refresh,
                                           queue_source="new_prediction" if refresh else "existing_prediction")
                    choice = _stage(gate, "S", state, montage(reference, current), record, event,
                                    directory, case["id"], step, spec.route == "random")
                    interval = int(choice["effective_choice"].split("_")[1])
                elif spec.route not in {"flat", "native"} and not abstain:
                    event["skipped_stages"].append({"stage": "S", "reason": "fixed_schedule_ablation"})
                due = next_check(step, interval)
                record["chosen_check_intervals"].append(interval)
                event.update(next_check_due=due, chosen_interval=interval)
            elif empty and due is not None:
                # An adaptive check can cross queue exhaustion. B/new VLA are
                # necessary, but neither rebase the pending clock nor invoke S.
                event.update(next_check_due=due, schedule_preserved=True)
                event["skipped_stages"].append({"stage": "S", "reason": "preserve_pending_check"})
            event.update(replan=refresh, chosen_solver_steps=budget)
            count = min(10, len(actions) - cursor, max_steps - step)
            if due is not None:
                count = min(count, due - step)
            if count <= 0:
                raise ValueError("No valid action prefix or next check is not in the future")
            prefix = {"start_step": step, "prediction_cursor_start": cursor, "actions": []}
            event["executed_prefix"] = prefix
            for index in range(count):
                action, before = actions[cursor], current["state"]
                result = env.request({"command": "step", "action": action,
                                      "capture": index + 1 == count or (record["steps"] + 1) % 10 == 0}, timeout=180)
                current = result["observation"]
                recent.append({"action": action, "state_delta": [b - a for a, b in zip(before, current["state"])]})
                transitions.write(json.dumps({"step": record["steps"] + 1, "before_state": before,
                                              "action": action, "after_state": current["state"]}, allow_nan=False) + "\n")
                prefix["actions"].append(action)
                cursor += 1
                record["steps"] += 1
                record["reused_steps"] += int(not refresh)
                if "images" in current and (record["steps"] % 10 == 0 or result["terminal"]):
                    frames.append(current)
                if result["terminal"]:
                    record.update(success=result["success"], status="success" if result["success"] else "native_step_budget")
                    break
            prefix.update(count=len(prefix["actions"]), end_step=record["steps"])
            event["wall_seconds"] = time.perf_counter() - rollout_started
            if result["terminal"]:
                break
        record["rollout_seconds"] = time.perf_counter() - rollout_started
    except Exception as exc:
        record.update(status="setup_error" if rollout_started is None else "runtime_error",
                      error=f"{type(exc).__name__}: {exc}")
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


def aggregate_reports(reports, tasks, modes, seeds_per_task):
    report = merge_reports(reports, tasks, modes, seeds_per_task)
    report.update(protocol=PROTOCOL, noise_schema=NOISE_SCHEMA,
                  scope="Frozen-weight hierarchical mechanism exploration; whole-policy paired episodes, not same-state interventions",
                  current_training="No fine-tuning performed; no trained contribution established",
                  random_policy="Independent uniform operational I/B/S choices; not compute matched",
                  flat_condition="Legacy parallel four binary slots; no conditional new-queue scheduling; not a single-factor comparison")
    report["mechanism_comparisons"] = [{**c, **paired_comparison(report["rows"], c["reference"], c["treatment"])}
                                       for c in CONTRASTS if c["reference"] in modes and c["treatment"] in modes]
    for mode, summary in report["summary"].items():
        group = [r for r in report["rows"] if r["mode"] == mode]
        summary.update(stage_calls={s: sum(r.get("stage_calls", {}).get(s, 0) for r in group) for s in STAGE_OPTIONS},
                       fallback_counts={s: sum(r.get("fallback_counts", {}).get(s, 0) for r in group) for s in STAGE_OPTIONS},
                       forced_replans=sum(r.get("forced_replans", 0) for r in group),
                       solver_steps_total=sum(sum(r.get("solver_steps_per_call", [])) for r in group),
                       solver_step_histogram=dict(Counter(k for r in group for k in r.get("solver_steps_per_call", []))))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker-python", required=True)
    p.add_argument("--pi05-url", required=True)
    p.add_argument("--gate-url", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--modes", nargs="+", choices=list(MODE_SPECS), default=list(MODE_SPECS))
    p.add_argument("--seeds-per-task", type=int, default=5)
    p.add_argument("--seed-start", type=int, default=3000)
    p.add_argument("--seed-budget", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--episode-timeout", type=int, default=3600)
    p.add_argument("--task-config", choices=("demo_clean",), default="demo_clean")
    p.add_argument("--continue-threshold", type=float, default=.55)
    p.add_argument("--evidence-threshold", type=float, default=.65)
    for flag in ("warmup", "require-gate-success", "stable-case-order", "compact-report",
                 "continue-preparation-errors", "continue-runtime-errors"):
        p.add_argument("--" + flag, action="store_true")
    p.add_argument("--checkpoint-root", type=Path)
    args = p.parse_args()
    import re
    if (not args.tasks or len(set(args.tasks)) != len(args.tasks)
            or any(not re.fullmatch(r"[a-z][a-z0-9_]{0,70}", t) for t in args.tasks)
            or len(set(args.modes)) != len(args.modes) or args.seeds_per_task < 1
            or args.seed_budget < args.seeds_per_task or args.seed_start < 0 or args.max_steps < 0
            or args.episode_timeout <= 0 or not 0 <= args.continue_threshold <= 1
            or not 0 <= args.evidence_threshold <= 1):
        p.error("Invalid task selection, protocol budget or threshold")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = prepare_cases(args, args.output)
    rows, archives = [], []
    def report_now():
        healthy = not any(r["status"] in SCORING_ERRORS or r.get("gate_errors") for r in rows)
        complete = len(rows) == len(args.tasks) * args.seeds_per_task * len(args.modes) and healthy
        report = aggregate_reports([{"rows": rows, "complete": complete}], args.tasks, args.modes, args.seeds_per_task)
        report.update(case_order=cases, scene_archives=archives,
                      schedule={"observation_grid": 10, "native_horizon": 50, "interval_choices": [10, 20, 40],
                                "solver_choices": [5, 10], "seed_start": args.seed_start,
                                "queue_exhaustion": "force prediction; preserve pending check; no extra I/S"},
                      updated_at=datetime.now(timezone.utc).isoformat())
        write(args.output / "report.json", report)
        return report
    report_now()
    for case in cases:
        order = list(args.modes)
        random.Random(noise_seed(case["id"] + ":mode-order", 0)).shuffle(order)
        expected = None
        for mode in order:
            row = episode(args, case, mode, args.output / f"{case['id']}--{mode}", expected)
            expected = expected or row.get("initial_fingerprint")
            rows.append(compact_row(row))
            report_now()
            print(json.dumps({"case": case["id"], "mode": mode, "status": row["status"],
                              "finished_episodes": len(rows)}), flush=True)
            if row["status"] in SCORING_ERRORS and not args.continue_runtime_errors:
                raise RuntimeError("Model/interface error, not a scored task failure: " + str(row.get("error")))
        if args.checkpoint_root:
            archives.append(archive_case(args.output, case, args.modes, args.checkpoint_root))
            report_now()
    if not report_now()["complete"]:
        raise RuntimeError("Incomplete or errored experiment; inspect retained paired results")


if __name__ == "__main__":
    main()
