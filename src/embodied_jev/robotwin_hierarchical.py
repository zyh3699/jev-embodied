"""Frozen-weight sequential I -> B -> actual VLA queue -> S mechanism.

Scores are categorical model scores, NOT calibrated task-success probabilities.
No simulator state, task identity, reward or future outcome belongs in evidence.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import math
import random

PROTOCOL = "robotwin2-hierarchical-ibs-v1"
NOISE_SCHEMA = "robotwin2-mechanism-control-step-v1"


def noise_seed(case_id, control_step):
    # Lazy import keeps the gate venv's prompt constants standard-library-only.
    # The runner uses the existing authoritative implementation, not a new RNG.
    from .robotwin_mechanism import noise_seed as shared_seed, NOISE_SCHEMA as shared_schema
    if shared_schema != NOISE_SCHEMA:
        raise ValueError("Shared VLA noise schema changed; update the hierarchical protocol explicitly")
    return shared_seed(case_id, control_step)


STAGE_OPTIONS = {
    "I": ("continue", "replan", "uncertain"),
    "B": ("steps_5", "steps_10", "uncertain"),
    "S": ("check_10", "check_20", "check_40", "uncertain"),
}
STAGE_QUESTIONS = {
    "I": ("Should the robot continue the supplied existing action queue or request a new VLA prediction? "
          "Balance task success and computational waiting time. Replanning can respond to observed deviations "
          "but costs a new prediction. Do not infer unseen contact or success. Choose uncertain when the "
          "supplied evidence does not support a choice.",
          (("continue", "Keep the existing queue."), ("replan", "Discard the remaining queue and predict again."),
           ("uncertain", "Insufficient evidence to choose."))),
    "B": ("A new VLA prediction has been selected or is required by an empty queue. Which flow solver "
          "iteration count should this prediction use? Balance task success and computational waiting time. "
          "Five uses fewer updates; ten uses more computation but does not guarantee better actions. "
          "Both predict the same 50-action horizon. Solver iterations are not executed control steps.",
          (("steps_5", "Use 5 flow solver iterations."), ("steps_10", "Use 10 flow solver iterations."),
           ("uncertain", "Insufficient evidence to choose a solver budget."))),
    "S": ("Inspect the supplied SELECTED action queue, after the intervention and any real VLA prediction. "
          "How many native control steps should pass before the next JEV check? Balance task success and "
          "computational waiting time. Shorter intervals can detect deviations earlier; longer intervals "
          "save JEV calls. This is not action length or solver iterations. Queue exhaustion still forces a "
          "new prediction without moving an already scheduled check. Do not assume future observations.",
          (("check_10", "Check after 10 control steps."), ("check_20", "Check after 20 control steps."),
           ("check_40", "Check after 40 control steps."), ("uncertain", "Insufficient evidence to choose."))),
}
HIERARCHICAL_STATE_FIELDS = frozenset({"selected_replan", "selected_solver_steps", "queue_source"})


@dataclass(frozen=True)
class ModeSpec:
    route: str
    interval: int | None = 40
    choose_schedule: bool = False
    choose_budget: bool = False


# Literal keys are intentionally readable by the stdlib deployment packager.
MODE_SPECS = {
    "pi05-native": ModeSpec("native", None),
    "replan10-k10": ModeSpec("fixed", 10),
    "replan40-k10": ModeSpec("fixed", 40),
    "jev-flat": ModeSpec("flat", 40, True, True),
    "jev-hier-replan": ModeSpec("hier"),
    "jev-hier-replan-schedule": ModeSpec("hier", 40, True),
    "jev-hier-full": ModeSpec("hier", 40, True, True),
    "random-hier-full": ModeSpec("random", 40, True, True),
}
CONTRASTS = (
    {"id": "fixed_frequency", "reference": "replan40-k10", "treatment": "replan10-k10"},
    {"id": "intervention", "reference": "replan40-k10", "treatment": "jev-hier-replan"},
    {"id": "schedule", "reference": "jev-hier-replan", "treatment": "jev-hier-replan-schedule"},
    {"id": "budget", "reference": "jev-hier-replan-schedule", "treatment": "jev-hier-full"},
    {"id": "flat_vs_hierarchy", "reference": "jev-flat", "treatment": "jev-hier-full",
     "note": "Package comparison, not a single-factor test: old flat four binary slots versus conditional "
             "I/B/S with uncertainty and an additional 20-step option."},
    {"id": "uniform_random", "reference": "random-hier-full", "treatment": "jev-hier-full",
     "note": "Uniform random choices, NOT matched computation."},
)


def validate_stage(stage, answer):
    if stage not in STAGE_OPTIONS:
        raise ValueError("Expected hierarchical stage I, B or S")
    if not isinstance(answer, dict) or answer.get("stage") != stage:
        raise ValueError("Hierarchical response stage mismatch")
    scores = answer.get("probabilities")
    if not isinstance(scores, dict) or set(scores) != set(STAGE_OPTIONS[stage]):
        raise ValueError("Unexpected hierarchical candidates")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           or not 0 <= v <= 1 for v in scores.values()) or abs(sum(scores.values()) - 1.) > 1e-4:
        raise ValueError("Invalid categorical model scores")
    return {key: float(scores[key]) for key in STAGE_OPTIONS[stage]}


def resolve_stage(stage, answer):
    scores = validate_stage(stage, answer)
    winners = [key for key, value in scores.items() if value == max(scores.values())]
    choice = winners[0] if len(winners) == 1 else None
    fallback = choice is None or choice == "uncertain"
    effective = ({"I": "continue", "B": "steps_10", "S": "check_10"}[stage]
                 if fallback else choice)
    return {"model_choice": choice, "effective_choice": effective, "fallback": fallback,
            "fallback_reason": ("score_tie" if choice is None else "model_uncertain") if fallback else None,
            "selection_source": "fixed_fallback" if fallback else "model"}


def uniform_choice(case_id, step, stage):
    """Preregistered independent uniform draws over operational choices, not abstentions."""
    if stage not in STAGE_OPTIONS or type(step) is not int or step < 0:
        raise ValueError("Invalid random stage/time")
    digest = hashlib.sha256(f"{PROTOCOL}:uniform:{case_id}:{step}:{stage}".encode()).digest()
    options = STAGE_OPTIONS[stage][:-1]
    selected = random.Random(int.from_bytes(digest[:8], "big")).choice(options)
    return {"model_choice": None, "random_choice": selected, "effective_choice": selected,
            "fallback": False, "fallback_reason": None, "selection_source": "uniform_random",
            "draw_probabilities": {key: 1 / len(options) for key in options}}


def next_check(step, interval):
    if type(step) is not int or step < 0 or step % 10 or type(interval) is not int or interval not in (10, 20, 40):
        raise ValueError("Checks require the 10-step grid and interval 10/20/40")
    return step + interval


class HierarchicalGateClient:
    def __init__(self, url, timeout=120, *, transport=None):
        import httpx
        self.client = httpx.Client(base_url=url.rstrip("/"), timeout=timeout, trust_env=False, transport=transport)

    def health(self):
        response = self.client.get("/health")
        response.raise_for_status()
        return response.json()

    def _post(self, endpoint, state, image, **extra):
        if not isinstance(state, dict) or not isinstance(image, bytes) or not image:
            raise ValueError("Expected public evidence and image bytes")
        payload = {"state": state, "image_base64": base64.b64encode(image).decode(),
                   "context_format": state.get("context_format", "full-v1"), **extra}
        response = self.client.post(endpoint, json=payload)
        response.raise_for_status()
        result = response.json()
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return {**result, "input_sha256": digest}

    def choose_stage(self, stage, state, image):
        result = self._post("/decide-hierarchical", state, image, stage=stage)
        return {**result, "probabilities": validate_stage(stage, result)}

    def choose_flat(self, state, image):
        from .robotwin_mechanism import validate_answer
        result = self._post("/decide-control", state, image)
        return {**result, "distributions": validate_answer(result)}

    def close(self):
        self.client.close()
