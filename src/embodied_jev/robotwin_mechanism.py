"""Pure controls for the eight-arm RoboTwin mechanism pilot.

Checks use robot control time, independently of action-queue exhaustion.  Call
``decision`` at a scheduled check, including t=0.  Between checks the runner must
cache the last solver budget: an exhausted queue forces a VLA request, not a new
JEV request or a change to the pending check time.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import math

import httpx


SLOT_OPTIONS = {
    "replan": ("continue", "replan"),
    "interval": ("check_10", "check_40"),
    "compute": ("steps_5", "steps_10"),
    "evidence": ("sufficient", "uncertain"),
}
NOISE_SCHEMA = "robotwin2-mechanism-control-step-v1"


@dataclass(frozen=True)
class ModeSpec:
    use_jev: bool
    check_interval: int | None
    choose_replan: bool = False
    choose_interval: bool = False
    choose_compute: bool = False
    fixed_solver_steps: int = 10


MODE_SPECS = {
    "pi05-native": ModeSpec(False, None),
    "replan40-k10": ModeSpec(False, 40),
    "jev-check40-k10": ModeSpec(True, 40, choose_replan=True),
    "jev-check10-k10": ModeSpec(True, 10, choose_replan=True),
    "jev-adaptive-check-k10": ModeSpec(True, 40, choose_replan=True, choose_interval=True),
    "replan40-k5": ModeSpec(False, 40, fixed_solver_steps=5),
    "jev-budget-check40": ModeSpec(True, 40, choose_compute=True),
    "jev-joint": ModeSpec(True, 40, choose_replan=True, choose_interval=True, choose_compute=True),
}

# These are policy-level paired contrasts, not physical-snapshot interventions.
# Each JEV arm consumes the same four slots; unused choices are masked by mode.
CONTRASTS = (
    {"id": "scheduled_replanning", "reference": "pi05-native", "treatment": "replan40-k10",
     "changes": "Absolute 40-step forced replanning versus full-queue execution."},
    {"id": "replan_selection", "reference": "replan40-k10", "treatment": "jev-check40-k10",
     "changes": "JEV selects continue/replan; check cadence and solver budget are fixed."},
    {"id": "fixed_check_frequency", "reference": "jev-check40-k10", "treatment": "jev-check10-k10",
     "changes": "Only the fixed JEV check cadence changes."},
    {"id": "adaptive_checks_vs_40", "reference": "jev-check40-k10", "treatment": "jev-adaptive-check-k10",
     "changes": "JEV chooses the next 10/40-step interval; the replan rule and k=10 remain fixed."},
    {"id": "adaptive_checks_vs_10", "reference": "jev-check10-k10", "treatment": "jev-adaptive-check-k10",
     "changes": "Adaptive checks versus the frequent fixed-check control."},
    {"id": "fixed_solver_budget", "reference": "replan40-k10", "treatment": "replan40-k5",
     "changes": "Only the fixed internal solver budget changes, not the 50-action horizon."},
    {"id": "adaptive_budget_vs_10", "reference": "replan40-k10", "treatment": "jev-budget-check40",
     "changes": "JEV chooses k=5/10; both arms force replanning at the same 40-step cadence."},
    {"id": "adaptive_budget_vs_5", "reference": "replan40-k5", "treatment": "jev-budget-check40",
     "changes": "Adaptive solver budget versus the low fixed-budget control."},
    {"id": "joint_adds_budget", "reference": "jev-adaptive-check-k10", "treatment": "jev-joint",
     "changes": "Add adaptive solver budgets to JEV replan selection and adaptive checks."},
    {"id": "joint_package", "reference": "jev-check40-k10", "treatment": "jev-joint",
     "changes": "Joint interval and budget changes; not a single-factor attribution."},
)


@dataclass(frozen=True)
class Decision:
    replan: bool
    interval: int | None
    solver_steps: int
    queue_forced: bool
    gate_replan: bool | None


def _spec(mode):
    try:
        return MODE_SPECS[mode]
    except (KeyError, TypeError) as exc:
        raise ValueError("Unknown mechanism mode") from exc


def _control_step(value):
    if type(value) is not int or value < 0:
        raise ValueError("Control step must be a nonnegative integer")
    return value


def _threshold(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Threshold must be a finite probability")
    return value


def validate_answer(answer):
    """Validate all four binary distributions and return a detached float copy.

    The distributions are model scores, not calibrated probabilities of robot
    success.  Additional top-level response metadata is allowed.
    """
    if not isinstance(answer, dict) or not isinstance(answer.get("distributions"), dict):
        raise ValueError("Expected mechanism distributions")
    distributions = answer["distributions"]
    if set(distributions) != set(SLOT_OPTIONS):
        raise ValueError("Expected exactly four mechanism slots")
    checked = {}
    for slot, options in SLOT_OPTIONS.items():
        values = distributions[slot]
        if not isinstance(values, dict) or set(values) != set(options):
            raise ValueError("Unexpected options in " + slot)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or not 0 <= value <= 1 for value in values.values()):
            raise ValueError("Invalid probabilities in " + slot)
        if abs(sum(values.values()) - 1.) > 1e-4:
            raise ValueError("Probabilities must sum to one in " + slot)
        checked[slot] = {key: float(values[key]) for key in options}
    return checked


def decision(mode, answer=None, *, queue_empty=False, continue_threshold=.55, evidence_threshold=.65):
    """Evaluate one scheduled check; this function does not advance a clock.

    Every JEV check validates the identical four-slot response, even if some
    choices are masked.  Evidence gates reuse only, as in the frozen protocol.
    Interval/compute argmax ties select the shorter interval / higher budget.
    """
    spec = _spec(mode)
    if type(queue_empty) is not bool:
        raise ValueError("queue_empty must be a boolean")
    _threshold(continue_threshold)
    _threshold(evidence_threshold)
    gate_replan = None
    interval, solver_steps = spec.check_interval, spec.fixed_solver_steps
    if spec.use_jev:
        scores = validate_answer(answer)
        gate_replan = not (scores["replan"]["continue"] >= continue_threshold
                           and scores["evidence"]["sufficient"] >= evidence_threshold)
        replan = gate_replan if spec.choose_replan else True
        if spec.choose_interval:
            interval = 40 if scores["interval"]["check_40"] > scores["interval"]["check_10"] else 10
        if spec.choose_compute:
            solver_steps = 5 if scores["compute"]["steps_5"] > scores["compute"]["steps_10"] else 10
    else:
        if answer is not None:
            raise ValueError("This mode does not consume a JEV answer")
        replan = spec.check_interval is not None
    return Decision(replan=queue_empty or replan, interval=interval, solver_steps=solver_steps,
                    queue_forced=queue_empty, gate_replan=gate_replan)


def initial_due(mode):
    """All scheduled modes check at t=0; native has no check schedule."""
    return None if _spec(mode).check_interval is None else 0


def is_due(control_step, due):
    step = _control_step(control_step)
    return due is not None and step >= _control_step(due)


def next_due(mode, control_step, choice=None):
    """Advance ONLY after a scheduled check, never after queue exhaustion.

    Fixed schedules stay on absolute multiples even if the caller was late.
    Adaptive schedules use the selected 10/40-step interval from this check.
    ``choice`` may be the Decision itself or its integer interval.
    """
    spec, step = _spec(mode), _control_step(control_step)
    if step % 10:
        raise ValueError("Scheduled checks must use the 10-control-step grid")
    if spec.check_interval is None:
        return None
    if spec.choose_interval:
        interval = choice.interval if isinstance(choice, Decision) else choice
        if type(interval) is not int or interval not in (10, 40):
            raise ValueError("Adaptive checks require a selected 10/40-step interval")
        return step + interval
    interval = spec.check_interval
    return (step // interval + 1) * interval


def noise_seed(case_id, control_step):
    """Common initial solver noise at a shared case/time, independent of arm/k.

    This intentionally differs from the old prediction-index noise scheme, so
    new runs must record NOISE_SCHEMA and must not claim old/new noise equality.
    """
    if not isinstance(case_id, str) or not case_id or "\x00" in case_id:
        raise ValueError("Expected a nonempty case identifier without NUL")
    step = _control_step(control_step)
    payload = f"{NOISE_SCHEMA}\0{case_id}\0{step}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


class MechanismGateClient:
    def __init__(self, url, timeout=60, *, transport=None):
        self.client = httpx.Client(base_url=url.rstrip("/"), timeout=timeout,
                                   trust_env=False, transport=transport)

    def health(self):
        response = self.client.get("/health")
        response.raise_for_status()
        return response.json()

    def choose(self, state, image):
        if not isinstance(state, dict) or not isinstance(image, bytes) or not image:
            raise ValueError("Expected a state dictionary and nonempty image bytes")
        state_bytes = json.dumps(state, sort_keys=True, allow_nan=False).encode()
        payload = {"state": state, "image_base64": base64.b64encode(image).decode(),
                   "context_format": state.get("context_format", "full-v1")}
        response = self.client.post("/decide-control", json=payload)
        response.raise_for_status()
        result = response.json()
        checked = validate_answer(result)
        return {**result, "distributions": checked,
                "input_sha256": hashlib.sha256(state_bytes + image).hexdigest()}

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()
