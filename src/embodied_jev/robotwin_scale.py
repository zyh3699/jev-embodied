"""Pure scheduling/statistics helpers for task-parallel, paired RoboTwin runs."""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

FULL_MODES = ("pi05-native", "pi05-decider-sparse", "pi05-random-sparse")
DEVELOPMENT_TASKS = {"open_microwave", "open_laptop", "handover_block", "lift_pot",
                     "stack_bowls_three", "put_bottles_dustbin"}
RANDOM_REPLAN_PROBABILITY = 41 / 145


def random_replan(case_id, opportunity, probability=RANDOM_REPLAN_PROBABILITY):
    """Independent case/checkpoint RNG; never changes VLA sampling noise."""
    if type(opportunity) is not int or opportunity < 0 or not 0 <= probability <= 1:
        raise ValueError("Invalid random-replan schedule")
    seed = hashlib.sha256(f"robotwin2-random-control:{case_id}:{opportunity}".encode()).digest()
    return random.Random(int.from_bytes(seed[:8], "big")).random() < probability


def shard_tasks(tasks, count, step_limits=None):
    if type(count) is not int or not 1 <= count <= len(tasks) or len(set(tasks)) != len(tasks):
        raise ValueError("Expected unique tasks and 1..task_count GPU lanes")
    limits = step_limits or {task: 1 for task in tasks}
    if set(tasks) - set(limits) or any(type(limits[t]) is not int or limits[t] <= 0 for t in tasks):
        raise ValueError("Each task must have a positive official step limit")
    shards, loads = [[] for _ in range(count)], [0] * count
    for task in sorted(tasks, key=lambda t: (-limits[t], t)):
        index = min(range(count), key=lambda i: (loads[i], i))
        shards[index].append(task)
        loads[index] += limits[task]
    return shards


def read_official_step_limits(path):
    """Frozen upstream catalogue is a flat string-to-integer YAML mapping."""
    import re
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([a-z][a-z0-9_]*):\s*([1-9][0-9]*)", line)
        if not match or match[1] in values:
            raise ValueError("Unexpected official step-limit catalogue")
        values[match[1]] = int(match[2])
    return values


def compact_row(row):
    value = {key: item for key, item in row.items() if key != "events"}
    value["audit_file"] = f"{row['id']}--{row['mode']}/result.json"
    value["event_count"] = len(row.get("events", []))
    return value


def wilson(successes, count):
    if not count:
        return None
    z = 1.959963984540054
    p, denominator = successes / count, 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def statistics_for(rows, modes=FULL_MODES):
    summary = {}
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        scored = [r for r in group if type(r.get("success")) is bool and r["status"] not in {"setup_error", "runtime_error"}]
        tasks = sorted({r["case"]["task"] for r in scored})
        per_task = {}
        for task in tasks:
            entries = [r for r in scored if r["case"]["task"] == task]
            wins = sum(r["success"] for r in entries)
            per_task[task] = {"n": len(entries), "successes": wins, "success_rate": wins / len(entries),
                              "wilson_95": wilson(wins, len(entries))}
        latencies = [r["rollout_seconds"] for r in scored if "rollout_seconds" in r]
        summary[mode] = {"n": len(group), "scored": len(scored), "successes": sum(r["success"] for r in scored),
                         "success_rate": sum(r["success"] for r in scored) / len(scored) if scored else None,
                         "wilson_95": wilson(sum(r["success"] for r in scored), len(scored)),
                         "task_macro_success_rate": statistics.mean(v["success_rate"] for v in per_task.values()) if per_task else None,
                         "per_task": per_task, "rollout_seconds_total": sum(latencies),
                         "rollout_seconds_mean": statistics.mean(latencies) if latencies else None,
                         "vla_calls": sum(r.get("vla_calls", 0) for r in group),
                         "gate_calls": sum(r.get("gate_calls", 0) for r in group),
                         "gate_errors": sum(len(r.get("gate_errors", [])) for r in group),
                         "errors": len(group) - len(scored)}
    return summary


def merge_reports(reports, tasks, modes=FULL_MODES, seeds_per_task=10):
    rows, seen = [], set()
    for report in reports:
        for row in report.get("rows", []):
            key = (row["id"], row["mode"])
            if key in seen:
                raise ValueError(f"Duplicate paired result across lanes: {key}")
            if row["mode"] not in modes or row["case"]["task"] not in tasks:
                raise ValueError("Unexpected task or route in lane result")
            seen.add(key)
            rows.append(row)
    cases = {}
    for row in rows:
        cases.setdefault(row["id"], {})[row["mode"]] = row
    for case, routes in cases.items():
        fingerprints = {r.get("initial_fingerprint") for r in routes.values()}
        if len(fingerprints - {None}) > 1:
            raise ValueError(f"Cross-route fingerprint mismatch: {case}")
    summary = statistics_for(rows, modes)
    expected = len(tasks) * seeds_per_task * len(modes)
    complete = (len(rows) == expected and all(report.get("complete") for report in reports)
                and all(set(routes) == set(modes) for routes in cases.values())
                and all(summary[m]["per_task"].get(t, {}).get("n") == seeds_per_task for m in modes for t in tasks)
                and not any(summary[m]["errors"] or summary[m]["gate_errors"] for m in modes))
    comparisons = {}
    for mode in modes:
        if mode == "pi05-native" or "pi05-native" not in modes:
            continue
        paired = [(routes["pi05-native"], routes[mode]) for routes in cases.values()
                  if "pi05-native" in routes and mode in routes and
                  all(type(routes[m].get("success")) is bool and routes[m]["status"] not in {"setup_error", "runtime_error"}
                      for m in ("pi05-native", mode))]
        both = [(a, b) for a, b in paired if a["success"] and b["success"]]
        deltas = [summary[mode]["per_task"][t]["success_rate"] - summary["pi05-native"]["per_task"][t]["success_rate"]
                  for t in tasks if t in summary[mode]["per_task"] and t in summary["pi05-native"]["per_task"]]
        bootstrap = []
        if deltas:
            rng = random.Random(20261021)
            bootstrap = sorted(statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(3000))
        comparisons[mode] = {"paired_n": len(paired),
                             "gains": [b["id"] for a, b in paired if b["success"] and not a["success"]],
                             "losses": [b["id"] for a, b in paired if a["success"] and not b["success"]],
                             "both_success_n": len(both),
                             "both_success_native_seconds": sum(a.get("rollout_seconds", 0) for a, b in both),
                             "both_success_mode_seconds": sum(b.get("rollout_seconds", 0) for a, b in both),
                             "task_macro_difference": statistics.mean(deltas) if deltas else None,
                             "task_bootstrap_95": [bootstrap[75], bootstrap[2924]] if bootstrap else None}
    return {"protocol": "robotwin2-full50-clean-v1", "planned": expected, "recorded": len(rows),
            "complete": complete, "all_gate_requests_valid": not any(r.get("gate_errors") for r in rows),
            "tasks": tasks, "modes": list(modes), "seeds_per_task": seeds_per_task,
            "summary": summary, "paired_vs_native": comparisons,
            "new_tasks_for_gate_evaluation": [t for t in tasks if t not in DEVELOPMENT_TASKS],
            "evaluation_splits": {"six_development_tasks": statistics_for([r for r in rows if r["case"]["task"] in DEVELOPMENT_TASKS], modes),
                                  "additional_tasks": statistics_for([r for r in rows if r["case"]["task"] not in DEVELOPMENT_TASKS], modes)},
            "statistics_note": "Wilson intervals over episodes; paired differences use task-level bootstrap. Full completeness required for final claims.",
            "rows": rows}
