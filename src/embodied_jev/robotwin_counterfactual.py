"""Standard-library controls for policy-relative, replay-audited branch data.

Audit equality is a necessary check, not a proof that every hidden simulator
contact/controller state has been restored. Audit data must never be model input.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import statistics

PROTOCOL = "robotwin2-counterfactual-pilot-v1"
REFERENCE_POLICY_VERSION = "common-prefix10-then-relative40-k10-v1"
REFERENCE_POLICY = {
    "version": REFERENCE_POLICY_VERSION,
    "first_common_control_steps": 10,
    "first_tail_refresh": "anchor_step + 10",
    "tail_refresh_interval": 40,
    "tail_solver_steps": 10,
    "queue_exhaustion": "force k10 VLA without changing the tail clock",
    "scope": "policy-relative terminal outcomes, not universally optimal decisions",
}
BRANCHES = ("C", "R5", "R10")
REPLAY_TOLERANCES = {"robot_qpos_atol": 1e-7, "audit_numeric_atol": 1e-7,
                     "rgb": "exact_sha256", "rng": "exact", "rtol": 0.0}
PUBLIC_INPUT_FIELDS = frozenset({"task", "reference_observation", "current_observation", "robot_info",
                                "remaining_actions", "prediction_age_steps", "recent_executed_actions"})


def sanitize_public_input(value):
    """Project only deployable evidence, even if an imported record has extras."""
    result = {k: deepcopy(v) for k, v in value.items() if k in PUBLIC_INPUT_FIELDS}
    for name in ("reference_observation", "current_observation"):
        if isinstance(result.get(name), dict):
            result[name] = {k: v for k, v in result[name].items() if k in ("state", "prompt", "images")}
    if isinstance(result.get("robot_info"), dict):
        result["robot_info"] = {k: v for k, v in result["robot_info"].items() if k in ("arm_dim", "ee_dim")}
    if isinstance(result.get("recent_executed_actions"), list):
        result["recent_executed_actions"] = [{k: v for k, v in item.items() if k in ("action", "state_delta")}
                                             for item in result["recent_executed_actions"]]
    return result


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def stable_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def branch_noise_seed(case_id, anchor_step, replicate, control_step=0):
    """Same exogenous initial sampler noise across C/R5/R10 at a shared time."""
    if not isinstance(case_id, str) or not case_id or "\0" in case_id:
        raise ValueError("Invalid case identity")
    values = [case_id, _integer(anchor_step, "anchor_step"), _integer(replicate, "replicate"),
              _integer(control_step, "control_step")]
    return int(stable_id([PROTOCOL, "paired-sampler", *values])[:8], 16)


def budget_plan(tasks, seeds_per_task=1, anchors_per_scene=2, replicates=2,
                branch_seconds=(180, 480)):
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Unique nonempty task list required")
    scenes = len(tasks) * _integer(seeds_per_task, "seeds_per_task", 1)
    anchors = scenes * _integer(anchors_per_scene, "anchors_per_scene", 1)
    executions = anchors * len(BRANCHES) * _integer(replicates, "replicates", 1)
    return {"protocol": PROTOCOL, "phase": "intervention_budget", "tasks": list(tasks),
            "scenes": scenes, "maximum_anchors": anchors, "maximum_branch_executions": executions,
            "branches": list(BRANCHES), "replicates": replicates,
            "reference_policy": REFERENCE_POLICY, "interval_labels": "always masked in phase I/B",
            "gpu_hours_scenario": [executions * x / 3600 for x in branch_seconds],
            "assumptions": "180-480 seconds per branch, one exclusively allocated GPU; excludes donors, preparation, screening, training, storage and idle time",
            "note": "Early terminals/missing anchors/failed replay reduce valid data, not the planned denominator."}


def validate_replay(expected, actual, tolerances=None):
    """Compare exact RGB, qpos, task counters, RNG and available physics audit."""
    tol = {**REPLAY_TOLERANCES, **(tolerances or {})}
    for key in ("robot_qpos_atol", "audit_numeric_atol"):
        if not isinstance(tol[key], (float, int)) or isinstance(tol[key], bool) or not math.isfinite(tol[key]) or tol[key] < 0:
            raise ValueError("Invalid replay tolerance")
    errors, maximum = [], 0.0

    def compare(a, b, path, atol):
        nonlocal maximum
        if isinstance(a, bool) or a is None or isinstance(a, str):
            if type(a) is not type(b) or a != b:
                errors.append(path + ": unequal")
        elif isinstance(a, (float, int)) and not isinstance(a, bool):
            if isinstance(b, bool) or not isinstance(b, (float, int)) or not math.isfinite(a) or not math.isfinite(b):
                errors.append(path + ": non-finite/missing number")
            else:
                maximum = max(maximum, abs(a-b))
                if abs(a-b) > atol:
                    errors.append(path + ": numeric mismatch")
        elif isinstance(a, list):
            if not isinstance(b, list) or len(a) != len(b):
                errors.append(path + ": list shape mismatch")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    compare(x, y, f"{path}[{i}]", atol)
        elif isinstance(a, dict):
            if not isinstance(b, dict) or set(a) != set(b):
                errors.append(path + ": field mismatch")
            else:
                for key in a:
                    compare(a[key], b[key], path + "." + key, atol)
        else:
            errors.append(path + ": unsupported data")

    try:
        from .robotwin_protocol import CAMERAS, image_bytes
        a, b = expected["observation"], actual["observation"]
        if len(a["state"]) != 14 or len(b["state"]) != 14:
            errors.append("robot qpos must contain 14 values")
        compare(a["state"], b["state"], "robot_qpos", tol["robot_qpos_atol"])
        compare(a["prompt"], b["prompt"], "task_prompt", 0)
        for camera in CAMERAS:
            image_bytes(a["images"][camera]); image_bytes(b["images"][camera])
            if a["images"][camera]["sha256"] != b["images"][camera]["sha256"]:
                errors.append("RGB mismatch: " + camera)
        for name, snapshot in (("expected", expected), ("actual", actual)):
            audit = snapshot["audit_state"]
            if audit.get("schema") != "robotwin-audit-v1" or audit.get("complete") is not True:
                errors.append(name + ": unavailable/incomplete physics audit")
            for field in ("actors", "articulations", "rng_sha256", "task_counters"):
                if not audit.get(field):
                    errors.append(name + ": missing audit " + field)
            def require_vector(value, length=None):
                return (isinstance(value, list) and bool(value) and (length is None or len(value) == length)
                        and all(type(x) in (int, float) and math.isfinite(x) for x in value))
            for kind in ("actors", "articulations"):
                for identity, item in audit.get(kind, {}).items():
                    pose = item.get("pose", {})
                    valid = require_vector(pose.get("p"), 3) and require_vector(pose.get("q"), 4)
                    if kind == "actors":
                        valid = valid and all(require_vector(item.get(k), 3) for k in ("linear_velocity", "angular_velocity"))
                    else:
                        # A zero-DOF articulation legitimately has empty joint arrays.
                        valid = valid and all(isinstance(item.get(k), list) and
                            all(type(x) in (int, float) and math.isfinite(x) for x in item[k]) for k in ("qpos", "qvel"))
                        valid = valid and len(item["qpos"]) == len(item["qvel"])
                        valid = valid and all(require_vector(item.get(k), 3) for k in ("root_linear_velocity", "root_angular_velocity"))
                    if not valid:
                        errors.append(name + ": incomplete pose/velocity audit " + kind + "." + identity)
            rng = audit.get("rng_sha256", {})
            if any(not isinstance(rng.get(k), str) or len(rng[k]) != 64 for k in ("python", "numpy", "torch_cpu")):
                errors.append(name + ": incomplete RNG audit")
            if type(audit.get("task_counters", {}).get("take_action_cnt")) is not int:
                errors.append(name + ": missing action-count audit")
        compare(expected["audit_state"], actual["audit_state"], "audit_state", tol["audit_numeric_atol"])
        compare(expected["audit_state"]["rng_sha256"], actual["audit_state"]["rng_sha256"], "rng", 0)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append("Missing or invalid replay evidence: " + str(exc))
    return {"valid": not errors, "errors": errors, "max_numeric_difference": maximum,
            "tolerances": tol, "scope": "available audited fields only; not a complete physical snapshot certificate"}


def _contrast(record, left, right, min_replicates, min_effect):
    """Positive effect means right improves over left; outcomes remain noisy."""
    rows, duplicates = {}, set()
    for row in record.get("branches", []):
        key = (row.get("branch"), row.get("replicate"))
        if key in rows:
            duplicates.add(key)
        rows[key] = row
    pairs = []
    for replicate in range(record.get("replicates", 0)):
        a, b = rows.get((left, replicate)), rows.get((right, replicate))
        if not a or not b or (left, replicate) in duplicates or (right, replicate) in duplicates:
            continue
        if any(x.get("valid") is not True or type(x.get("success")) is not bool
               or x.get("matched_state_id") != record.get("matched_state_id")
               or x.get("reference_policy_version") != record.get("reference_policy_version") for x in (a, b)):
            continue
        pairs.append((a, b))
    differences = [int(b["success"])-int(a["success"]) for a, b in pairs]
    effect = statistics.mean(differences) if differences else None
    # Conflicting paired signs are not a confident preference with this pilot's tiny m.
    conflicting = any(d > 0 for d in differences) and any(d < 0 for d in differences)
    valid = len(pairs) >= min_replicates and effect is not None and abs(effect) >= min_effect and not conflicting
    return {"mask": valid, "left": left, "right": right, "paired_n": len(pairs), "effect": effect,
            "rescues": sum(d > 0 for d in differences), "harms": sum(d < 0 for d in differences),
            "reason": None if valid else "insufficient, close, or conflicting paired outcomes",
            "interpretation": "Monte Carlo paired success difference under the declared reference policy, not individual causal truth"}


def export_labels(records, min_replicates=2, min_effect=.25):
    _integer(min_replicates, "min_replicates", 2)
    if isinstance(min_effect, bool) or not isinstance(min_effect, (int, float)) or not 0 < min_effect <= 1:
        raise ValueError("min_effect must be in (0,1]")
    samples = []
    for record in records:
        common = {"anchor_id": record["anchor_id"], "case": record["case"], "step": record["step"],
                  "reference_policy_version": record.get("reference_policy_version"),
                  "policy_dependent": True, "input_ref": record.get("input_ref"),
                  "matched_state_id": record.get("matched_state_id")}
        common["outcomes"] = [{key: deepcopy(row.get(key)) for key in (
            "branch", "replicate", "valid", "status", "success", "steps", "continuation_steps",
            "cost", "matched_state_id", "reference_policy_version", "sampling_seeds")}
            for row in record.get("branches", [])]
        common["evidence_note"] = "Small-sample empirical outcomes; hard preferences are not confidence guarantees."
        if record.get("public_input"):
            common["input"] = sanitize_public_input(record["public_input"])
        intervention = _contrast(record, "C", "R10", min_replicates, min_effect)
        budget = _contrast(record, "R10", "R5", min_replicates, min_effect)
        if (record.get("valid") is not True or record.get("phase") != "intervention_budget"
                or record.get("reference_policy_version") != REFERENCE_POLICY_VERSION
                or not record.get("matched_state_id")):
            intervention.update(mask=False, reason="invalid anchor or unsupported phase")
            budget.update(mask=False, reason="invalid anchor or unsupported phase")
        intervention["target"] = int(intervention["effect"] > 0) if intervention["mask"] else None
        # Do not let an oracle R5 win turn a C-vs-R10 non-win into an intervention label.
        if intervention.get("target") != 1:
            budget.update(mask=False, reason="budget target is conditional on a supported R10 intervention")
        budget["target"] = (5 if budget["effect"] > 0 else 10) if budget["mask"] else None
        common["targets"] = {"intervention": intervention, "budget": budget,
                             "interval": {"mask": False, "target": None, "reason": "phase I/B does not supervise next-check timing"}}
        samples.append(common)
    return {"schema": "robotwin-counterfactual-labels-v1", "policy_dependent": True,
            "min_replicates": min_replicates, "min_effect": min_effect,
            "samples": samples, "summary": {"anchors": len(samples),
                **{key + "_labels": sum(s["targets"][key]["mask"] for s in samples)
                   for key in ("intervention", "budget", "interval")}}}
