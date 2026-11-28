"""Task-independent reuse of unmodified VLA actions; no object or skill rules."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from dataclasses import dataclass, field

import httpx

from .phase2_compare import decode_png, validate_action_chunk
from .adaptive_codec import compact_gate_state, serialize_gate_state


OPTIONS = {
    "continue": "Execute only the next short prefix of the existing predicted actions.",
    "replan": "Discard the remaining prediction and query the VLA using the latest observation.",
}
QUESTION = (
    "Should this robot continue its next action prefix or refresh its prediction? "
    "Compare reference and current camera views, measured robot states, executed actions and the "
    "next proposed actions. Replan if new evidence contradicts the prediction or the evidence "
    "is insufficient. Moving toward the task is not evidence that a grasp has succeeded. "
    "Do not infer unseen contact, force, object pose or task success."
)


@dataclass
class ActionQueue:
    max_steps: int
    actions: list = field(default_factory=list)
    cursor: int = 0
    generation: int = 0

    def __post_init__(self):
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= 50:
            raise ValueError("Queue horizon must be between 1 and 50 steps")

    def replace(self, actions):
        checked = validate_action_chunk(actions)
        self.actions = checked[:self.max_steps]
        self.cursor = 0
        self.generation += 1

    @property
    def remaining(self):
        return len(self.actions) - self.cursor

    def peek(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("Prefix length must be a positive integer")
        return [list(action) for action in self.actions[self.cursor:self.cursor + count]]

    def take(self, count):
        actions = self.peek(count)
        self.cursor += len(actions)
        return actions


def validate_distribution(values, keys):
    if not isinstance(values, dict) or set(values) != set(keys):
        raise ValueError("Decision must score exactly the supplied candidates")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise ValueError("Invalid decision probabilities")
    if abs(sum(values.values()) - 1.) > 1e-4:
        raise ValueError("Decision probabilities must sum to one")
    return {key: float(values[key]) for key in keys}


def gate_decision(answer, threshold=.8, evidence_threshold=.8):
    probabilities = validate_distribution(answer["probabilities"], OPTIONS)
    evidence = validate_distribution(answer["evidence_probabilities"], ("sufficient", "uncertain"))
    # These thresholds are experimental controls, not a probability of physical success.
    reuse = probabilities["continue"] >= threshold and evidence["sufficient"] >= evidence_threshold
    return "continue" if reuse else "replan"


def compare_image(reference, current, tile=224):
    """One labelled image accepted by upstream's single-image vision interface."""
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (tile * 2, (tile + 24) * 2), "#101820")
    draw = ImageDraw.Draw(canvas)
    for row, (label, observation) in enumerate((("REFERENCE", reference), ("CURRENT", current))):
        for col, view in enumerate(("external", "wrist")):
            image = Image.open(io.BytesIO(decode_png(observation["images"][view]))).convert("RGB")
            image = image.rotate(180).resize((tile, tile), Image.Resampling.LANCZOS)
            x, y = col * tile, row * (tile + 24)
            draw.text((x + 4, y + 4), f"{label} {view}", fill="white")
            canvas.paste(image, (x, y + 24))
    output = io.BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()


def public_state(reference, current, queue, prefix, recent):
    # Explicit allowlist: never include worker observation dictionaries, rewards,
    # object coordinates, segmentation, depth, evaluator results or future states.
    state = {
        "task": current["prompt"],
        "robot_state_fields": ["tcp_x", "tcp_y", "tcp_z", "rx", "ry", "rz", "finger_0", "finger_1"],
        "reference_robot_state": reference["state"], "current_robot_state": current["state"],
        "prediction_age_steps": queue.cursor, "remaining_steps": queue.remaining,
        "next_actions": queue.peek(prefix), "recent_executed_actions": recent[-prefix:],
        "action_contract": "LIBERO OSC_POSE: normalized world XYZ, axis-angle delta, gripper; 20 Hz",
        "image_layout": "top: reference external/wrist; bottom: current external/wrist; images upright",
    }
    # Serializing here also rejects NaN before any network request.
    json.dumps(state, allow_nan=False)
    return state


def sparse_gate_due(opportunity, interval):
    """Audit the first eligible boundary, then every Nth boundary, across plans.

    Other boundaries reuse the ORIGINAL VLA prediction without a model judgment.
    This is an explicit open-loop ablation, not a safety-certified policy.
    """
    if type(opportunity) is not int or opportunity < 0 or type(interval) is not int or interval < 1:
        raise ValueError("Invalid sparse audit schedule")
    return opportunity % interval == 0


class VisionGateClient:
    def __init__(self, url, timeout=30):
        self.client = httpx.Client(base_url=url.rstrip("/"), timeout=timeout, trust_env=False)

    def health(self):
        response = self.client.get("/health")
        response.raise_for_status()
        return response.json()

    def choose(self, state, image):
        payload = {"state": state, "image_base64": base64.b64encode(image).decode(),
                   "question": QUESTION, "options": OPTIONS,
                   "context_format": state.get("context_format", "full-v1")}
        response = self.client.post("/decide", json=payload)
        response.raise_for_status()
        result = response.json()
        validate_distribution(result["probabilities"], OPTIONS)
        validate_distribution(result["evidence_probabilities"], ("sufficient", "uncertain"))
        result["input_sha256"] = hashlib.sha256(
            json.dumps(state, sort_keys=True, allow_nan=False).encode() + image).hexdigest()
        return result

    def close(self):
        self.client.close()
