"""Fresh-scene, paired tests of replan, JEV check timing and flow budgets.

Only the runtime schedule and sampler budget change. Robot actions, success
conditions, action horizon and official physics remain upstream-native.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import tarfile
import time

import httpx

from .robotwin_compare import prepare_cases, save_media, worker, write
from .robotwin_protocol import action_chunk, fingerprint, gate_state, montage
from .adaptive_codec import compact_gate_state
from .robotwin_scale import compact_row, merge_reports
from .robotwin_mechanism import (
    MODE_SPECS, MechanismGateClient, decision, initial_due, is_due, next_due,
    noise_seed, NOISE_SCHEMA, CONTRASTS,
)

PROTOCOL = "robotwin2-three-decisions-hard8-v1"
SCORING_ERRORS = {"setup_error", "runtime_error"}


def infer(client, observation, seed, steps):
    started = time.perf_counter()
    response = client.post("/infer", json={**observation, "sampling_seed": seed, "num_steps": steps})
    response.raise_for_status()
    value = response.json()
    if value.get("num_steps") != steps or len(value.get("actions", [])) != 50:
        raise ValueError("VLA must acknowledge the requested solver budget and return H=50")
    return value, time.perf_counter() - started


def evidence(reference, current, actions, cursor, recent, info, step, solver_steps):
    state = gate_state(reference, current, actions, cursor, 10, recent, info)
    state["control_step"] = step
    state["queue_empty"] = cursor >= len(actions)
    state["last_solver_steps"] = solver_steps
    state["action_horizon"] = 50
    # No case IDs, random seeds, success labels, expert state or future images.
    return compact_gate_state(state)


def episode(args, case, mode, directory, expected=None):
    directory.mkdir()
    spec = MODE_SPECS[mode]
    record = {"id": case["id"], "case": case, "mode": mode, "success": None,
              "status": "setup_error", "steps": 0, "vla_calls": 0, "gate_calls": 0,
              "gate_errors": [], "vla_seconds": [], "gate_seconds": [],
              "solver_steps_per_call": [], "model_reported_seconds": [],
              "jev_check_steps": [], "chosen_check_intervals": [],
              "reused_steps": 0, "events": [], "protocol": PROTOCOL,
              "noise_schema": NOISE_SCHEMA}
    env = worker(args, directory / "worker.log")
    client = httpx.Client(base_url=args.pi05_url, timeout=600, trust_env=False)
    gate = MechanismGateClient(args.gate_url, timeout=120)
    frames, transitions = [], None
    started, rollout_started = time.perf_counter(), None
    try:
        result = env.request({"command": "reset", "case": case}, timeout=600)
        current, info = result["observation"], result["robot_info"]
        identity = fingerprint(current)
        record.update(initial_fingerprint=identity, robot_info=info,
                      render_device=result.get("render_device"))
        if expected is not None and identity != expected:
            raise ValueError("Paired initial state/image/prompt fingerprint mismatch")
        if result["success"]:
            raise ValueError("Already successful before any action")
        native_limit = result.get("step_limit")
        max_steps = args.max_steps or native_limit
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("Positive official control-step budget required")
        metadata = client.get("/health").json()
        record.update(native_step_limit=native_limit, max_steps=max_steps,
                      policy_runtime=metadata, gate_runtime=gate.health())
        if metadata["dimension"] != result["dimension"] or metadata.get("native_horizon") != 50:
            raise ValueError("Native action contract must be unchanged: 14D, H=50")
        if metadata["dimension"] != 14:
            raise ValueError("Expected RoboTwin Aloha 14D actions")
        # Both models stay resident and both sampler budgets warm up in every
        # arm. These requests perform no simulator action and are not scored.
        if args.warmup:
            warm = {"vla": [], "gate": [], "scope": "unscored; no robot action; both models resident"}
            for budget in (5, 10):
                for repeat in range(2):
                    value, elapsed = infer(client, current, noise_seed(case["id"] + ":warmup", repeat), budget)
                    warm["vla"].append({"num_steps": budget, "seconds": elapsed})
            for queue in ([], value["actions"], value["actions"]):
                state = evidence(current, current, queue, 0, [], info, 0, 10)
                tick = time.perf_counter()
                answer = gate.choose(state, montage(current, current))
                decision("jev-joint", answer, queue_empty=not queue)
                warm["gate"].append({"seconds": time.perf_counter() - tick})
            write(directory / "warmup.json", warm)
        actions, cursor, reference, recent = [], 0, current, []
        due = initial_due(mode)
        budget = spec.fixed_solver_steps
        actual_budget = budget
        record.update(success=False, status="step_budget")
        frames.append(current)
        transitions = (directory / "transitions.jsonl").open("x")
        rollout_started = time.perf_counter()
        while record["steps"] < max_steps:
            step = record["steps"]
            if time.perf_counter() - rollout_started >= args.episode_timeout:
                record["status"] = "time_budget"
                break
            empty = cursor >= len(actions)
            refresh = empty
            event = {"step": step, "prediction_age": cursor, "check_due": due,
                     "queue_empty": empty, "queue_forced": empty,
                     "cached_solver_steps": budget,
                     "reason": "queue_exhausted" if empty else "remaining_actions"}
            if is_due(step, due):
                answer = None
                if spec.use_jev:
                    tick = time.perf_counter()
                    record["gate_calls"] += 1
                    record["jev_check_steps"].append(step)
                    try:
                        state = evidence(reference, current, actions, cursor, recent, info, step, actual_budget)
                        answer = gate.choose(state, montage(reference, current))
                        event.update(gate_evidence=state, answer=answer)
                    except Exception as exc:
                        record["gate_errors"].append(f"{type(exc).__name__}: {exc}")
                        record["events"].append(event)
                        raise
                    finally:
                        record["gate_seconds"].append(time.perf_counter() - tick)
                choice = decision(mode, answer, queue_empty=empty,
                                  continue_threshold=args.continue_threshold,
                                  evidence_threshold=args.evidence_threshold)
                refresh, budget = choice.replan, choice.solver_steps
                due = next_due(mode, step, choice)
                event.update(reason="scheduled_replan" if refresh else "scheduled_continue",
                             next_check_due=due, chosen_interval=choice.interval,
                             chosen_solver_steps=budget, queue_forced=choice.queue_forced,
                             gate_replan=choice.gate_replan)
                if choice.interval is not None:
                    record["chosen_check_intervals"].append(choice.interval)
            if refresh:
                seed = noise_seed(case["id"], step)
                value, elapsed = infer(client, current, seed, budget)
                actions = action_chunk(value["actions"], 14)
                actual_budget = budget
                cursor, reference, recent = 0, current, []
                record["vla_calls"] += 1
                record["vla_seconds"].append(elapsed)
                record["solver_steps_per_call"].append(budget)
                record["model_reported_seconds"].append(value.get("model_seconds"))
                event["new_prediction"] = {"sampling_seed": seed, "num_steps": budget, "actions": actions}
            # Queue exhaustion may force a new VLA call before the next check.
            # It neither calls JEV nor changes its independently scheduled due.
            count = min(10, len(actions) - cursor, max_steps - step)
            if due is not None:
                if due <= step:
                    raise ValueError("Next check must be in the future")
                count = min(count, due - step)
            if count <= 0:
                raise ValueError("No valid action prefix")
            for index in range(count):
                action = actions[cursor]
                before = current["state"]
                result = env.request({"command": "step", "action": action,
                                      "capture": index + 1 == count or (record["steps"] + 1) % 10 == 0}, timeout=180)
                current = result["observation"]
                recent.append({"action": action, "state_delta": [b - a for a, b in zip(before, current["state"])]})
                transitions.write(json.dumps({"step": record["steps"] + 1, "before_state": before,
                                              "action": action, "after_state": current["state"]}, allow_nan=False) + "\n")
                cursor += 1
                record["steps"] += 1
                record["reused_steps"] += int(not refresh)
                if "images" in current and (record["steps"] % 10 == 0 or result["terminal"]):
                    frames.append(current)
                if result["terminal"]:
                    record.update(success=result["success"], status="success" if result["success"] else "native_step_budget")
                    break
            event["wall_seconds"] = time.perf_counter() - rollout_started
            record["events"].append(event)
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


def paired_comparison(rows, reference, variant):
    by = {(r["id"], r["mode"]): r for r in rows if r["status"] not in SCORING_ERRORS}
    pairs = [(a, by[ident, variant]) for (ident, mode), a in by.items()
             if mode == reference and (ident, variant) in by]
    both = [(a, b) for a, b in pairs if a["success"] and b["success"]]
    return {"reference": reference, "variant": variant, "paired_n": len(pairs),
            "gains": [b["id"] for a, b in pairs if not a["success"] and b["success"]],
            "losses": [b["id"] for a, b in pairs if a["success"] and not b["success"]],
            "both_success_n": len(both),
            "both_success_reference_seconds": sum(a.get("rollout_seconds", 0) for a, b in both),
            "both_success_variant_seconds": sum(b.get("rollout_seconds", 0) for a, b in both)}


def aggregate_reports(reports, tasks, modes, seeds_per_task):
    report = merge_reports(reports, tasks, modes, seeds_per_task)
    report.update(protocol=PROTOCOL, noise_schema=NOISE_SCHEMA,
                  scope="exploratory hard-task subset selected only by historical native success; fresh scene seeds; unchanged third-party JEV weights",
                  selected_by="native historical success ascending, then task name; never JEV gains",
                  current_training="No fine-tuning performed; mechanism validation of the frozen Decider checkpoint")
    # Explicit contrasts isolate the three decisions; not just each vs native.
    report["mechanism_comparisons"] = [
        {**contrast, **paired_comparison(report["rows"], contrast["reference"], contrast["treatment"])}
        for contrast in CONTRASTS if contrast["reference"] in modes and contrast["treatment"] in modes]
    for mode, summary in report["summary"].items():
        group = [r for r in report["rows"] if r["mode"] == mode]
        summary.update(vla_request_seconds=sum(sum(r.get("vla_seconds", [])) for r in group),
                       jev_request_seconds=sum(sum(r.get("gate_seconds", [])) for r in group),
                       solver_steps_total=sum(sum(r.get("solver_steps_per_call", [])) for r in group),
                       solver_step_histogram=dict(Counter(str(n) for r in group for n in r.get("solver_steps_per_call", []))),
                       chosen_interval_histogram=dict(Counter(str(n) for r in group for n in r.get("chosen_check_intervals", []))))
    return report


def archive_case(output, case, modes, destination):
    """Only a single archive object per completed paired scene touches OSS."""
    destination.mkdir(parents=True, exist_ok=True)
    filename = case["id"] + ".tar.gz"
    local, target = output / filename, destination / filename
    if target.exists():
        raise ValueError("Never overwrite an existing paired-scene archive")
    with tarfile.open(local, "w:gz", compresslevel=1) as stream:
        for mode in modes:
            name = f"{case['id']}--{mode}"
            stream.add(output / name, arcname=name)
        for name in ("report.json", "case-preparation.json"):
            stream.add(output / name, arcname=name)
    local_hash = hashlib.sha256()
    with local.open("rb") as src:
        for chunk in iter(lambda: src.read(8 * 1024**2), b""):
            local_hash.update(chunk)
    digest = local_hash.hexdigest()
    with local.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst, 8 * 1024**2)
    remote_hash = hashlib.sha256()
    with target.open("rb") as src:
        for chunk in iter(lambda: src.read(8 * 1024**2), b""):
            remote_hash.update(chunk)
    if remote_hash.hexdigest() != digest:
        raise ValueError("Paired-scene archive verification failed")
    # This exact local tar is generated by this function; rollouts remain intact.
    local.unlink()
    return {"case": case["id"], "archive": str(target), "sha256": digest}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker-python", required=True)
    p.add_argument("--pi05-url", required=True)
    p.add_argument("--gate-url", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--modes", nargs="+", choices=list(MODE_SPECS), default=list(MODE_SPECS))
    p.add_argument("--seeds-per-task", type=int, default=5)
    p.add_argument("--seed-start", type=int, default=2000)
    p.add_argument("--seed-budget", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--episode-timeout", type=int, default=3600)
    p.add_argument("--task-config", choices=("demo_clean",), default="demo_clean")
    p.add_argument("--continue-threshold", type=float, default=.55)
    p.add_argument("--evidence-threshold", type=float, default=.65)
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--require-gate-success", action="store_true")
    p.add_argument("--stable-case-order", action="store_true")
    p.add_argument("--compact-report", action="store_true")
    p.add_argument("--continue-preparation-errors", action="store_true")
    p.add_argument("--continue-runtime-errors", action="store_true")
    p.add_argument("--checkpoint-root", type=Path)
    args = p.parse_args()
    import re
    if (not args.tasks or len(set(args.tasks)) != len(args.tasks) or
            any(not re.fullmatch(r"[a-z][a-z0-9_]{0,70}", t) for t in args.tasks)):
        p.error("Unique safe task names required")
    if (len(set(args.modes)) != len(args.modes) or args.seeds_per_task < 1 or
            args.seed_budget < args.seeds_per_task or args.seed_start < 0 or args.max_steps < 0 or
            args.episode_timeout <= 0 or not 0 <= args.continue_threshold <= 1 or
            not 0 <= args.evidence_threshold <= 1):
        p.error("Invalid protocol budget or threshold")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = prepare_cases(args, args.output)
    rows, archives = [], []
    def report_now():
        healthy = not any(r["status"] in SCORING_ERRORS or r.get("gate_errors") for r in rows)
        complete = len(rows) == len(args.tasks) * args.seeds_per_task * len(args.modes) and healthy
        report = aggregate_reports([{"rows": rows, "complete": complete}], args.tasks, args.modes, args.seeds_per_task)
        report.update(case_order=cases, scene_archives=archives,
                      schedule={"observation_prefix": 10, "native_horizon": 50,
                                "interval_choices": [10, 40], "solver_choices": [5, 10],
                                "seed_start": args.seed_start, "continue_threshold": args.continue_threshold,
                                "evidence_threshold": args.evidence_threshold},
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
                              "steps": row["steps"], "vla_calls": row["vla_calls"], "jev_calls": row["gate_calls"],
                              "finished_episodes": len(rows)}, ensure_ascii=False), flush=True)
            if row["status"] in SCORING_ERRORS and not args.continue_runtime_errors:
                raise RuntimeError("Model/interface error, not a scored task failure: " + str(row.get("error")))
        if args.checkpoint_root:
            archives.append(archive_case(args.output, case, args.modes, args.checkpoint_root))
            print(json.dumps({"paired_scene_archived": archives[-1]}), flush=True)
            report_now()
    final = report_now()
    if not final["complete"]:
        raise RuntimeError("Incomplete or errored experiment; inspect retained paired results")


if __name__ == "__main__":
    main()
