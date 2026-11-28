"""Frozen JEV-call timing replay; no reference outcomes enter policy inputs."""
import hashlib
import json
from pathlib import Path
import re

CHECKPOINT_MODE = "pi05-checkpoint-replan"
REFERENCE_MODE = "pi05-decider-sparse"
SCHEMA = "robotwin2-checkpoint-reference-v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def load_reference_cases(path, expected_sha256, tasks, seeds_per_task, task_config="demo_clean"):
    if not expected_sha256 or file_sha256(path) != expected_sha256:
        raise ValueError("Frozen checkpoint manifest hash mismatch")
    manifest = json.loads(Path(path).read_text())
    if (manifest.get("schema") != SCHEMA or manifest.get("reference_mode") != REFERENCE_MODE
            or manifest.get("task_config") != task_config):
        raise ValueError("Frozen reference protocol/task configuration mismatch")
    allowed = ("id", "task", "seed", "prompt", "task_config", "expected_initial_fingerprint",
               "checkpoint_steps", "reference_steps", "native_step_limit")
    seen, grouped = set(), {task: [] for task in tasks}
    for case in manifest["cases"]:
        task, seed, identifier = case["task"], case["seed"], case["id"]
        if (not re.fullmatch(r"[a-z][a-z0-9_]{0,70}", task) or type(seed) is not int or seed < 0
                or identifier != f"{task}-{seed}" or identifier in seen):
            raise ValueError("Invalid or duplicate frozen scene identity")
        seen.add(identifier)
        steps, end, limit = case["checkpoint_steps"], case["reference_steps"], case["native_step_limit"]
        if (type(end) is not int or type(limit) is not int or not 0 < end <= limit
                or not isinstance(steps, list) or any(type(s) is not int or s <= 0 or s % 10 or s >= end for s in steps)
                or steps != sorted(set(steps))):
            raise ValueError("Invalid frozen JEV checkpoint schedule")
        if (case["task_config"] != task_config or not isinstance(case["prompt"], str) or not case["prompt"]
                or not re.fullmatch(r"[0-9a-f]{64}", case["expected_initial_fingerprint"])):
            raise ValueError("Invalid reference prompt/configuration/fingerprint")
        if task in grouped:
            # Only these public identity/timing fields reach the runner. No
            # reference success labels, future states, actions or answers.
            grouped[task].append({key: case[key] for key in allowed})
    selected = []
    for task in tasks:
        if len(grouped[task]) < seeds_per_task:
            raise ValueError("Not enough frozen reference cases for " + task)
        selected.extend(sorted(grouped[task], key=lambda x: x["seed"])[:seeds_per_task])
    return selected


def compare_with_reference(reference, supplement):
    """Paired descriptive comparison across runs; timings are not simultaneous."""
    originals = {(r["id"], r["mode"]): r for r in reference["rows"]}
    comparisons = {}
    for baseline in reference["modes"]:
        pairs = []
        for new in supplement["rows"]:
            if type(new.get("success")) is not bool or new["status"] in ("setup_error", "runtime_error"):
                continue
            old = originals.get((new["id"], baseline))
            if old is None or old.get("initial_fingerprint") != new.get("initial_fingerprint"):
                raise ValueError("Supplement/reference scene fingerprint mismatch")
            if (type(new.get("success")) is bool and new["status"] not in ("setup_error", "runtime_error")
                    and type(old.get("success")) is bool and old["status"] not in ("setup_error", "runtime_error")):
                pairs.append((old, new))
        both = [(a, b) for a, b in pairs if a["success"] and b["success"]]
        comparisons[baseline] = {
            "paired_n": len(pairs), "reference_successes": sum(a["success"] for a, b in pairs),
            "supplement_successes": sum(b["success"] for a, b in pairs),
            "gains": [b["id"] for a, b in pairs if b["success"] and not a["success"]],
            "losses": [b["id"] for a, b in pairs if a["success"] and not b["success"]],
            "both_success_n": len(both),
            "both_success_reference_seconds": sum(a["rollout_seconds"] for a, b in both),
            "both_success_supplement_seconds": sum(b["rollout_seconds"] for a, b in both)}
    return {"paired_vs_reference": comparisons,
            "scope": "Frozen-checkpoint replay ablation, separate execution date; timing differences are descriptive.",
            "censoring": "After the reference rollout ends, no JEV checkpoints are extrapolated; native queue-exhaustion replans continue.",
            "reference_success_labels_used_for_control": False}
