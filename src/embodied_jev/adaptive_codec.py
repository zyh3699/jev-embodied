"""Standard-library-only evidence codec, also usable in the private gate venv."""
import json
import math


def compact_gate_state(state):
    """Round only model evidence to four significant digits, never robot actions."""
    def rounded(value):
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Non-finite gate evidence")
            return float(format(value, ".4g"))
        if isinstance(value, list):
            return [rounded(item) for item in value]
        if isinstance(value, dict):
            return {key: rounded(item) for key, item in value.items()}
        return value
    result = rounded(state)
    result["recent_executed_actions"] = [
        [item["action"], item["state_delta"]] for item in result["recent_executed_actions"]]
    result["recent_row_fields"] = ["action", "state_delta"]
    result["context_format"] = "compact-v2"
    result["numeric_precision"] = "4 significant digits for decision evidence only; executed VLA actions unchanged"
    return result


def serialize_gate_state(state, context_format="full-v1"):
    if context_format not in {"full-v1", "compact-v2"}:
        raise ValueError("Unknown gate context format")
    options = {"separators": (",", ":")} if context_format == "compact-v2" else {}
    return json.dumps(state, allow_nan=False, ensure_ascii=False, **options)
