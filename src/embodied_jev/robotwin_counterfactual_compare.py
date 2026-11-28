"""Collect replay-audited C/R5/R10 branches, not assumed counterfactual gold.

The default phase holds the first 10 control steps and the subsequent reference
policy fixed across treatments. Interval targets are deliberately unavailable.
--plan imports only the standard library and the pure counterfactual helpers.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import random
import shutil
import tarfile
import time

from .robotwin_counterfactual import (
    BRANCHES, PROTOCOL, REFERENCE_POLICY, REFERENCE_POLICY_VERSION,
    REPLAY_TOLERANCES, branch_noise_seed, budget_plan, export_labels, stable_id,
    validate_replay, sanitize_public_input,
)
from .robotwin_protocol import action_chunk


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def worker(args, log):
    from .robotwin_compare import worker as create
    return create(args, log)


def prepare_cases(args, output):
    from .robotwin_compare import prepare_cases as prepare
    return prepare(args, output)


def client_for(args):
    import httpx
    return httpx.Client(base_url=args.pi05_url, timeout=600, trust_env=False)


def save_media(frames, directory):
    from .robotwin_compare import save_media as save
    return save(frames, directory)


def infer(client, observation, seed, budget):
    started = time.perf_counter()
    response = client.post("/infer", json={**observation, "sampling_seed": seed, "num_steps": budget})
    response.raise_for_status()
    value = response.json()
    actions = action_chunk(value["actions"], 14)
    if value.get("num_steps") != budget or len(actions) != 50:
        raise ValueError("VLA must acknowledge k=5/10 and return the unchanged H=50 contract")
    return actions, time.perf_counter()-started


def snapshot(env, observation):
    audit = env.request({"command": "audit_state"}, timeout=180)["audit_state"]
    return {"observation": deepcopy(observation), "audit_state": audit}


def donor(args, case, directory):
    """Native donor; save actual actions once so replay never invokes prefix VLA."""
    directory.mkdir()
    record = {"id": case["id"], "case": case, "status": "setup_error", "success": None,
              "steps": 0, "executed_actions": [], "anchors": [], "events": [],
              "vla_seconds": [], "reference_policy_version": REFERENCE_POLICY_VERSION}
    record["anchor_selection"] = anchor_selection(args)
    env, client, frames = None, None, []
    started = time.perf_counter()
    try:
        env = worker(args, directory / "worker.log")
        client = client_for(args)
        result = env.request({"command": "reset", "case": case}, timeout=600)
        current, info = result["observation"], result["robot_info"]
        if result.get("dimension") != 14 or result.get("success") or result.get("terminal", False):
            raise ValueError("Invalid initial native episode")
        limit = result["step_limit"]
        maximum = min(args.max_steps or limit, limit)
        record.update(native_step_limit=limit, max_steps=maximum, initial=snapshot(env, current))
        initial_check = validate_replay(record["initial"], record["initial"])
        record["initial_audit_validation"] = initial_check
        if not initial_check["valid"]:
            raise ValueError("Donor initial physics audit unavailable")
        if getattr(args, "warmup", False):
            warm = []
            for budget in (5, 10):
                for repeat in range(2):
                    _, seconds = infer(client, current, branch_noise_seed(case["id"]+":warm", 0, repeat), budget)
                    warm.append({"budget": budget, "seconds": seconds})
            record["warmup"] = warm
        actions, cursor, reference, recent = [], 0, current, []
        last_anchor_step = -args.anchor_stride
        rollout = time.perf_counter()
        while record["steps"] < maximum:
            step = record["steps"]
            if time.perf_counter()-started > args.episode_timeout:
                raise TimeoutError("Donor episode timeout")
            if (step >= getattr(args, "anchor_start_step", 10) and step % 10 == 0 and 0 < cursor < len(actions)
                    and len(record["anchors"]) < args.anchors_per_scene
                    and step-last_anchor_step >= args.anchor_stride):
                anchor_id = f"{case['id']}--t{step}"
                anchor = {"anchor_id": anchor_id, "case": case, "step": step,
                          "snapshot": snapshot(env, current), "queue": deepcopy(actions), "cursor": cursor,
                          "reference_observation": deepcopy(reference), "recent": deepcopy(recent),
                          "prefix_actions": deepcopy(record["executed_actions"]),
                          "robot_info": info, "max_steps": maximum, "native_step_limit": limit,
                          "initial": deepcopy(record["initial"])}
                anchor["matched_state_id"] = stable_id({key: anchor[key] for key in
                    ("snapshot", "queue", "cursor", "reference_observation", "recent", "step")})
                record["anchors"].append(anchor)
                last_anchor_step = step
            if cursor >= len(actions):
                actions, seconds = infer(client, current, branch_noise_seed(case["id"]+":donor", 0, 0, step), 10)
                record["vla_seconds"].append(seconds)
                record["events"].append({"step": step, "actions": deepcopy(actions)})
                cursor, reference, recent = 0, deepcopy(current), []
            action = actions[cursor]
            before = current["state"]
            result = env.request({"command": "step", "action": action,
                                  "capture": (step+1) % 10 == 0 or step+1 == maximum}, timeout=180)
            current = result["observation"]
            recent.append({"action": deepcopy(action), "state_delta": [b-a for a, b in zip(before, current["state"])]})
            record["executed_actions"].append(deepcopy(action))
            cursor += 1
            record["steps"] += 1
            if getattr(args, "save_media", False) and "images" in current:
                frames.append(current)
            if result["terminal"]:
                break
        record.update(success=bool(result.get("success", False)), status="complete",
                      rollout_seconds=time.perf_counter()-rollout)
    except Exception as exc:
        record.update(status="runtime_error" if record["steps"] else "setup_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        record["wall_seconds"] = time.perf_counter()-started
        for resource in (env, client):
            if resource is None:
                continue
            try:
                resource.close()
            except Exception as exc:
                record.setdefault("cleanup_errors", []).append(str(exc))
                record["status"] = "runtime_error"
        write(directory / "donor.json", record)
        if frames:
            save_media(frames, directory)
    return record


def run_branch(args, anchor, branch, replicate, directory):
    if branch not in BRANCHES or type(replicate) is not int or replicate < 0:
        raise ValueError("Invalid branch/replicate")
    directory.mkdir()
    row = {"anchor_id": anchor["anchor_id"], "case": anchor["case"], "branch": branch,
           "replicate": replicate, "valid": False, "status": "setup_error", "success": None,
           "steps": 0, "continuation_steps": 0, "matched_state_id": anchor["matched_state_id"],
           "reference_policy_version": REFERENCE_POLICY_VERSION, "sampling_seeds": [],
           "vla_seconds": [], "solver_steps_per_call": [], "executed_actions": [], "events": [],
           "cost": {}, "replay_checks": {}}
    env, client, frames = None, None, []
    started = time.perf_counter()
    try:
        env = worker(args, directory / "worker.log")
        client = client_for(args)
        tick = time.perf_counter()
        result = env.request({"command": "reset", "case": anchor["case"]}, timeout=600)
        current = result["observation"]
        if result.get("dimension") != 14 or result["step_limit"] != anchor["native_step_limit"]:
            raise ValueError("Reset native action/step contract changed")
        row["cost"]["reset_seconds"] = time.perf_counter()-tick
        tick = time.perf_counter()
        row["replay_checks"]["initial"] = validate_replay(anchor["initial"], snapshot(env, current))
        if not row["replay_checks"]["initial"]["valid"]:
            row["status"] = "invalid_initial_replay"
            return row
        prefix = action_chunk(anchor["prefix_actions"], 14)
        if len(prefix) != anchor["step"]:
            raise ValueError("Donor prefix length disagrees with anchor time")
        for index, action in enumerate(prefix):
            if time.perf_counter()-started > args.episode_timeout:
                raise TimeoutError("Replay timeout")
            result = env.request({"command": "step", "action": action,
                                  "capture": (index+1) % 10 == 0 or index+1 == len(prefix)}, timeout=180)
            current = result["observation"]
            row["steps"] += 1
            if result["terminal"]:
                raise ValueError("Prefix replay terminated before the nonterminal donor anchor")
        row["cost"]["replay_seconds"] = time.perf_counter()-tick
        tick = time.perf_counter()
        row["replay_checks"]["anchor"] = validate_replay(anchor["snapshot"], snapshot(env, current))
        row["cost"]["validation_seconds"] = time.perf_counter()-tick
        if not row["replay_checks"]["anchor"]["valid"]:
            row["status"] = "invalid_anchor_replay"
            return row
        actions, cursor = deepcopy(anchor["queue"]), anchor["cursor"]
        action_chunk(actions, 14)
        if branch == "C" and cursor >= len(actions):
            raise ValueError("Continue branch unavailable on an empty queue")
        first = True
        tail_due = anchor["step"] + 10
        rollout = time.perf_counter()
        while row["steps"] < anchor["max_steps"]:
            step = row["steps"]
            if time.perf_counter()-started > args.episode_timeout:
                raise TimeoutError("Branch continuation timeout")
            refresh = cursor >= len(actions)
            budget = 10
            if first and branch != "C":
                refresh, budget = True, 5 if branch == "R5" else 10
            if step >= tail_due:
                refresh, budget = True, 10
                tail_due = anchor["step"]+10 + ((step-anchor["step"]-10)//40+1)*40
            if refresh:
                seed = branch_noise_seed(anchor["case"]["id"], anchor["step"], replicate, step)
                actions, seconds = infer(client, current, seed, budget)
                cursor = 0
                row["sampling_seeds"].append({"step": step, "seed": seed})
                row["vla_seconds"].append(seconds)
                row["solver_steps_per_call"].append(budget)
                row["events"].append({"step": step, "budget": budget, "actions": deepcopy(actions)})
            action = actions[cursor]
            result = env.request({"command": "step", "action": action,
                                  "capture": (step+1) % 10 == 0 or step+1 == anchor["max_steps"]}, timeout=180)
            current = result["observation"]
            cursor += 1; row["steps"] += 1; row["continuation_steps"] += 1
            row["executed_actions"].append(deepcopy(action))
            first = False
            if getattr(args, "save_media", False) and "images" in current:
                frames.append(current)
            if result["terminal"]:
                break
        terminal = bool(result.get("terminal")) or anchor["max_steps"] == anchor["native_step_limit"]
        row.update(valid=terminal, status="success" if result.get("success") else ("native_step_budget" if terminal else "truncated_debug_budget"),
                   success=bool(result.get("success")) if terminal else None)
        row["cost"]["continuation_seconds"] = time.perf_counter()-rollout
    except Exception as exc:
        row.update(status="runtime_error" if row["replay_checks"] else "setup_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        row["cost"].update(wall_seconds=time.perf_counter()-started, vla_request_seconds=sum(row["vla_seconds"]))
        for resource in (env, client):
            if resource is None:
                continue
            try:
                resource.close()
            except Exception as exc:
                row.setdefault("cleanup_errors", []).append(str(exc))
                row.update(valid=False, status="runtime_error")
        write(directory / "result.json", row)
        if frames:
            save_media(frames, directory)
    return row


def aggregate_reports(reports, tasks, seeds_per_task=1, anchors_per_scene=1, replicates=2):
    donors, anchors, rows, seen = [], [], [], set()
    selection_rules = {json.dumps(report["anchor_selection"], sort_keys=True)
                       for report in reports if report.get("anchor_selection") is not None}
    if len(selection_rules) > 1:
        raise ValueError("Cannot aggregate different anchor selection rules")
    for report in reports:
        if report.get("reference_policy_version", REFERENCE_POLICY_VERSION) != REFERENCE_POLICY_VERSION:
            raise ValueError("Cannot aggregate different reference policies")
        donors.extend(report.get("donors", [])); anchors.extend(report.get("anchors", []))
        for row in report.get("rows", []):
            key = (row["anchor_id"], row["branch"], row["replicate"])
            if key in seen or row["case"]["task"] not in tasks:
                raise ValueError("Duplicate or unexpected counterfactual branch")
            seen.add(key); rows.append(row)
    if len({d["id"] for d in donors}) != len(donors) or len({a["anchor_id"] for a in anchors}) != len(anchors):
        raise ValueError("Duplicate donor or anchor across lanes")
    plan = budget_plan(tasks, seeds_per_task, anchors_per_scene, replicates)
    expected = plan["maximum_branch_executions"]
    if any(d["case"]["task"] not in tasks for d in donors):
        raise ValueError("Unexpected donor task")
    donor_tasks = Counter(d["case"]["task"] for d in donors)
    per_case_anchors = Counter(a["case"]["id"] for a in anchors)
    expected_pairs = {(branch, rep) for branch in BRANCHES for rep in range(replicates)}
    by_anchor = {a["anchor_id"]: set() for a in anchors}
    for row in rows:
        if row["anchor_id"] not in by_anchor or (row["branch"], row["replicate"]) not in expected_pairs:
            raise ValueError("Unexpected branch or replicate identity")
        by_anchor[row["anchor_id"]].add((row["branch"], row["replicate"]))
    collection_complete = (len(donors) == plan["scenes"] and len(anchors) == plan["maximum_anchors"] and len(rows) == expected
                           and all(donor_tasks[t] == seeds_per_task for t in tasks)
                           and all(per_case_anchors[d["id"]] == anchors_per_scene for d in donors)
                           and all(pairs == expected_pairs for pairs in by_anchor.values()))
    invalid = Counter(r["status"] for r in rows if not r.get("valid"))
    healthy = not invalid and all(d.get("status") == "complete" for d in donors)
    labels = export_labels(anchors)
    return {"protocol": PROTOCOL, "phase": "intervention_budget", "reference_policy_version": REFERENCE_POLICY_VERSION,
            "reference_policy": REFERENCE_POLICY, "replay_tolerances": REPLAY_TOLERANCES,
            "anchor_selection": json.loads(next(iter(selection_rules))) if selection_rules else None,
            "state_match_scope": "audited fields, not a full hidden-physics snapshot guarantee",
            "timing_note": "Branch wall includes reset/replay/validation; continuation cost excludes data restoration. GPU allocation hours require separate resource accounting.",
            "split": "training_collection_only", "tasks": list(tasks), "seeds_per_task": seeds_per_task,
            "anchors_per_scene": anchors_per_scene, "replicates": replicates,
            "planned": expected, "recorded": len(rows), "collection_complete": collection_complete,
            "complete": collection_complete and healthy, "all_replays_valid": bool(rows) and not invalid,
            "summary": {"donors": len(donors), "anchors": len(anchors), "valid_branches": sum(bool(r.get("valid")) for r in rows),
                        "unrecorded_branches": max(0, expected-len(rows)),
                        "invalid_counts": dict(invalid), "label_counts": labels["summary"],
                        "branch_wall_seconds": sum(r.get("cost", {}).get("wall_seconds", 0) for r in rows)},
            "donors": donors, "anchors": anchors, "rows": rows}


def archive_case(output, case, checkpoint_root):
    destination = Path(checkpoint_root); destination.mkdir(parents=True, exist_ok=True)
    target = destination / (case["id"] + ".tar.gz")
    if target.exists():
        raise ValueError("Never overwrite an existing scene archive")
    local = Path(output) / (case["id"] + ".tar.gz")
    with tarfile.open(local, "x:gz", compresslevel=1) as archive:
        archive.add(Path(output)/case["id"], arcname=case["id"])
        for name in ("report.json", "case-preparation.json", "labels.json"):
            archive.add(Path(output)/name, arcname=name)
    def checksum(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8*1024**2), b""):
                digest.update(chunk)
        return digest.hexdigest()
    digest = checksum(local)
    with local.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if checksum(target) != digest:
        raise ValueError("Archive checksum mismatch")
    local.unlink()
    return {"case": case["id"], "path": str(target), "sha256": digest}


def anchor_selection(args):
    return {"start_step": getattr(args, "anchor_start_step", 10), "minimum_stride": args.anchor_stride,
            "grid": 10, "rule": "first nonterminal, nonempty-queue grid boundaries at/after start; no future-success selection",
            "replicate_scope": "same saved prefix/state/queue; paired stochastic continuations, not independent state samples"}


def collect(args):
    if args.phase != "intervention_budget":
        raise ValueError("interval-bootstrap requires a separately validated trained reference gate and is not enabled in this pilot; no timing labels will be fabricated")
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    donors, anchors, rows, archives = [], [], [], []
    def save():
        report = aggregate_reports([{"donors": donors, "anchors": anchors, "rows": rows}], args.tasks,
                                   args.seeds_per_task, args.anchors_per_scene, args.replicates)
        report["scene_archives"] = archives
        report["anchor_selection"] = anchor_selection(args)
        write(output / "report.json", report)
        write(output / "labels.json", export_labels(anchors))
        return report
    save()
    try:
        cases = prepare_cases(args, output)
    except Exception as exc:
        report = save()
        report["preparation_error"] = f"{type(exc).__name__}: {exc}"
        write(output/"report.json", report)
        raise
    for case in cases:
        root = output / case["id"]; root.mkdir()
        source = donor(args, case, root / "donor")
        donors.append({k: v for k, v in source.items() if k not in {"anchors", "initial", "events", "executed_actions"}})
        sources = source["anchors"]
        for index in range(args.anchors_per_scene):
            anchor = sources[index] if index < len(sources) else None
            ident = anchor["anchor_id"] if anchor else f"{case['id']}--missing{index}"
            directory = root / ident; directory.mkdir()
            record = {"anchor_id": ident, "case": case, "step": anchor["step"] if anchor else None,
                      "phase": args.phase, "replicates": args.replicates, "reference_policy_version": REFERENCE_POLICY_VERSION,
                      "matched_state_id": anchor["matched_state_id"] if anchor else None,
                      "valid": anchor is not None, "branches": [],
                      "input_ref": {"path": str((directory/"anchor.json").relative_to(output)), "field": "public_input",
                                    "scene_archive": case["id"] + ".tar.gz"}}
            if anchor:
                public = {"task": case["prompt"], "reference_observation": anchor["reference_observation"],
                          "current_observation": anchor["snapshot"]["observation"], "robot_info": anchor["robot_info"],
                          "remaining_actions": anchor["queue"][anchor["cursor"]:],
                          "prediction_age_steps": anchor["cursor"], "recent_executed_actions": anchor["recent"][-10:]}
                write(directory / "anchor.json", {**anchor, "public_input": sanitize_public_input(public),
                                                   "audit_is_private": True, "reference_policy": REFERENCE_POLICY})
            else:
                record["invalid_reason"] = "Donor failed or ended before requested eligible anchor"
                write(directory / "anchor.json", record)
            for replicate in range(args.replicates):
                order = list(BRANCHES)
                random.Random(branch_noise_seed(case["id"] + ":branch-order", index, replicate)).shuffle(order)
                for branch in order:
                    if anchor:
                        row = run_branch(args, anchor, branch, replicate, directory / f"{branch}-r{replicate}")
                    else:
                        row = {"anchor_id": ident, "case": case, "branch": branch, "replicate": replicate,
                               "valid": False, "status": "missing_donor_anchor", "success": None,
                               "matched_state_id": None, "reference_policy_version": REFERENCE_POLICY_VERSION, "cost": {}}
                    row["audit_file"] = str((directory/f"{branch}-r{replicate}"/"result.json").relative_to(output)) if anchor else None
                    compact = {k: v for k, v in row.items() if k not in {"events", "executed_actions", "replay_checks"}}
                    rows.append(compact); record["branches"].append(compact)
                    print(json.dumps({"case": case["id"], "anchor": ident, "branch": branch,
                                      "replicate": replicate, "valid": row["valid"], "status": row["status"]}), flush=True)
            anchors.append(record)
            save()
        save()
        if args.checkpoint_root:
            archives.append(archive_case(output, case, args.checkpoint_root)); save()
        if source["status"] != "complete" and not args.continue_runtime_errors:
            raise RuntimeError("Donor runtime failure; partial report retained")
    return save()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--worker-python")
    p.add_argument("--pi05-url")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--seed-start", type=int, default=3000)
    p.add_argument("--seeds-per-task", type=int, default=1)
    p.add_argument("--seed-budget", type=int, default=100)
    p.add_argument("--anchors-per-scene", type=int, default=1)
    p.add_argument("--anchor-start-step", type=int, default=10)
    p.add_argument("--anchor-stride", type=int, default=50)
    p.add_argument("--replicates", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--episode-timeout", type=int, default=3600)
    p.add_argument("--phase", choices=("intervention_budget", "interval-bootstrap"), default="intervention_budget")
    p.add_argument("--task-config", choices=("demo_clean",), default="demo_clean")
    p.add_argument("--checkpoint-root", type=Path)
    for flag in ("plan", "warmup", "save-media", "stable-case-order", "compact-report", "continue-preparation-errors", "continue-runtime-errors"):
        p.add_argument("--"+flag, action="store_true")
    return p


def main(argv=None):
    p = parser(); args = p.parse_args(argv)
    if (len(set(args.tasks)) != len(args.tasks) or any(not re.fullmatch(r"[a-z][a-z0-9_]{0,70}", t) for t in args.tasks)
            or min(args.seeds_per_task, args.anchors_per_scene, args.replicates) < 1 or args.replicates < 2
            or args.seed_start < 0 or args.seed_budget < args.seeds_per_task or args.max_steps < 0
            or args.anchor_start_step < 10 or args.anchor_start_step % 10
            or args.anchor_stride < 10 or args.anchor_stride % 10 or args.episode_timeout <= 0):
        p.error("Invalid collection protocol budget")
    if args.phase != "intervention_budget":
        p.error("interval-bootstrap is unavailable without a validated trained reference-gate integration")
    if args.plan:
        plan = budget_plan(args.tasks, args.seeds_per_task, args.anchors_per_scene, args.replicates)
        plan["anchor_selection"] = anchor_selection(args)
        print(json.dumps(plan, indent=2))
        return 0
    if not args.output or not args.worker_python or not args.pi05_url:
        p.error("Collection requires --output, --worker-python and --pi05-url")
    report = collect(args)
    if not report["complete"]:
        raise RuntimeError("Incomplete or replay-invalid collection; inspect retained raw outcomes before training")
    return 0


if __name__ == "__main__":
    main()
