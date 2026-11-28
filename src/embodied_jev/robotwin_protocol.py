"""Dimension-aware native action transport; never clips or edits VLA actions."""
import base64
import hashlib
import io
import json
import math

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def sampling_seed(case_id, prediction_index):
    if type(prediction_index) is not int or prediction_index < 0:
        raise ValueError("Invalid prediction index")
    return int.from_bytes(hashlib.sha256(f"{case_id}:{prediction_index}".encode()).digest()[:4], "big")


def action_chunk(actions, dimension):
    if hasattr(actions, "tolist"):
        actions = actions.tolist()
    if not isinstance(actions, (list, tuple)) or not actions:
        raise ValueError("Empty native action prediction")
    result = []
    for row in actions:
        if not isinstance(row, (list, tuple)) or len(row) != dimension:
            raise ValueError("Native action dimension mismatch")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in row):
            raise ValueError("Non-finite/non-numeric native action")
        result.append(list(row))
    return result


def encode_image(array):
    from PIL import Image
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    data = output.getvalue()
    return {"encoding": "png", "data": base64.b64encode(data).decode(),
            "sha256": hashlib.sha256(data).hexdigest()}


def image_bytes(packet):
    data = base64.b64decode(packet["data"], validate=True)
    if packet["encoding"] != "png" or hashlib.sha256(data).hexdigest() != packet["sha256"]:
        raise ValueError("Invalid RGB camera packet")
    return data


def fingerprint(observation):
    fields = {"state": observation["state"], "prompt": observation["prompt"],
              "cameras": {key: observation["images"][key]["sha256"] for key in CAMERAS}}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def montage(reference, current, tile=128):
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (tile * 3, (tile + 24) * 2), "#101820")
    draw = ImageDraw.Draw(canvas)
    for row, (label, obs) in enumerate((("REFERENCE", reference), ("CURRENT", current))):
        for col, camera in enumerate(CAMERAS):
            image = Image.open(io.BytesIO(image_bytes(obs["images"][camera]))).convert("RGB")
            x, y = col * tile, row * (tile + 24)
            draw.text((x + 3, y + 4), f"{label} {camera}", fill="white")
            canvas.paste(image.resize((tile, tile)), (x, y + 24))
    result = io.BytesIO()
    canvas.save(result, format="PNG")
    return result.getvalue()


def gate_state(reference, current, actions, cursor, prefix, recent, robot_info):
    # Explicit public allowlist. No expert rollout, object state, segmentation,
    # reward, success flag or task-specific simulator information reaches gate.
    return {"task": current["prompt"], "reference_robot_state": reference["state"],
            "current_robot_state": current["state"], "robot_dimension_info": robot_info,
            "prediction_age_steps": cursor, "remaining_steps": len(actions) - cursor,
            "next_actions": actions[cursor:cursor + prefix],
            "recent_executed_actions": recent[-prefix:],
            "action_contract": "Native absolute joint targets; each arm's joints followed by its gripper, in official XPolicyLab order; benchmark-native qpos interpolation",
            "image_layout": "top reference, bottom current; columns head, left wrist, right wrist; native RGB, no rotation"}
