"""Local-only adapter for the upstream Decider vision forward-pass API.

Run in an isolated environment containing the pinned Mapika/decider checkout.
No chat completion, API key, remote model service, or generated robot action.
"""
import argparse
import base64
import io
import json
import math
from pathlib import Path
import threading
import time

from embodied_jev.adaptive_codec import serialize_gate_state
from embodied_jev.robotwin_hierarchical import STAGE_QUESTIONS, HIERARCHICAL_STATE_FIELDS


CONTROL_STATE_FIELDS = frozenset({
    "task", "reference_robot_state", "current_robot_state", "robot_dimension_info",
    "prediction_age_steps", "remaining_steps", "next_actions", "recent_executed_actions",
    "action_contract", "image_layout", "recent_row_fields", "context_format", "numeric_precision",
    "control_step", "queue_empty", "last_solver_steps", "action_horizon",
})


CONTROL_QUESTIONS = (
    ("replan", "Should the robot continue the existing action queue or replan with the latest observation? "
     "Balance task success against computational waiting time: reuse saves a new VLA computation, "
     "while replanning can respond to observed deviations at the cost of a new prediction. "
     "If remaining_steps is zero, the queue is empty: continue is unavailable and replan is required. "
     "Do not assume unseen contact, object state, or task success.",
     (("continue", "Continue the existing native action queue, avoiding a new VLA computation for now."),
      ("replan", "Discard the remaining queue and request a new VLA prediction, paying its computation waiting time."))),
    ("interval", "How many native robot control steps should pass before the next JEV check? "
     "Balance task success against computational waiting time. A shorter interval can reveal deviations "
     "earlier but invokes JEV more often; a longer interval saves JEV calls but delays the next check. "
     "This is the next JEV-check interval, not a number of model calls or flow solver iterations. "
     "Observation polling and replanning when the action queue is empty remain unchanged.",
     (("check_10", "Check again after 10 native control steps: an earlier deviation check with more JEV calls."),
      ("check_40", "Check again after 40 native control steps: fewer JEV calls with a longer unchecked interval."))),
    ("compute", "Which flow solver iteration count should the next VLA prediction use? "
     "Balance task success against computational waiting time. Five iterations use fewer solver updates; "
     "ten use more computation and more iterations, but do not guarantee a better prediction or task success. "
     "Both choices still predict the same native 50-action horizon. Solver iterations are not "
     "the action length or the number of control steps to execute. This choice applies to the next "
     "VLA call even if the current action queue continues first.",
     (("steps_5", "Use 5 flow solver iterations: fewer solver updates and less solver computation."),
      ("steps_10", "Use 10 flow solver iterations: more solver updates and computation, without guaranteed success."))),
    ("evidence", "Is the supplied visual and measured evidence sufficient to assess the next "
     "robot action prefix? This confidence slot concerns continuing the current actions, not "
     "certainty about which solver budget is best. Do not assume unseen object/contact state.",
     (("sufficient", "Sufficient evidence"), ("uncertain", "Uncertain or insufficient evidence"))),
)


def run_decision(request, model, metadata, temperature, torch, Example, Q, *, control=False, stage=None):
    """Shared, injectable forward path; no model loading or generated tokens."""
    from PIL import Image

    if stage is not None and stage not in STAGE_QUESTIONS:
        raise ValueError("Expected hierarchical stage I, B or S")
    if control or stage is not None:
        allowed = CONTROL_STATE_FIELDS | (HIERARCHICAL_STATE_FIELDS if stage is not None else frozenset())
        unknown = set(request.state) - allowed
        if unknown:
            raise ValueError("Unknown control evidence fields: " + ", ".join(sorted(unknown)))
    if not control and stage is None and set(request.options) != {"continue", "replan"}:
        raise ValueError("Expected continue and replan")
    text = serialize_gate_state(request.state, request.context_format)
    if len(text) > 14000:
        raise ValueError("State is too long; reduce prefix size rather than truncate evidence")
    data = base64.b64decode(request.image_base64, validate=True)
    with Image.open(io.BytesIO(data)) as decoded:
        if decoded.width * decoded.height > 1_000_000:
            raise ValueError("Image is too large")
        image = decoded.convert("RGB")
    started = time.perf_counter()
    if stage is not None:
        question, choices = STAGE_QUESTIONS[stage]
        schema = ((stage, question, choices),)
    elif control:
        schema = CONTROL_QUESTIONS
    else:
        schema = (
            ("replan", request.question, tuple(request.options.items())),
            ("evidence", "Is the supplied visual and measured evidence sufficient to assess the next "
             "robot action prefix? Do not assume unseen object/contact state.",
             (("sufficient", "Sufficient evidence"), ("uncertain", "Uncertain or insufficient evidence"))),
        )
    questions = [Q(question, [description for _, description in choices], 0)
                 for _, question, choices in schema]
    inputs = model.prepare([(image, Example(text, questions))], max_ctx_tokens=8192)
    prepared = time.perf_counter()
    distributions = {}
    with torch.inference_mode():
        logits = model.slot_logits(inputs)
        if (len(logits.shape) != 2 or logits.shape[0] != len(schema)
                or logits.shape[1] < max(len(choices) for _, _, choices in schema)):
            raise ValueError(f"Expected {len(schema)} decision slots with all candidates")
        # Normalize only the actual candidates, including explicit abstention.
        rows = [torch.softmax(logits[index, :len(choices)] / temperature, -1).cpu().tolist()
                for index, (_, _, choices) in enumerate(schema)]
        for index, (name, _, choices) in enumerate(schema):
            probabilities = rows[index]
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
                raise ValueError("Invalid model probabilities")
            distributions[name] = dict(zip((key for key, _ in choices), probabilities))
    finished = time.perf_counter()  # .cpu().tolist() above completes device work.
    result = {"forward_seconds": finished - started, "preprocess_seconds": prepared - started,
              "model_seconds": finished - prepared, "context_format": request.context_format,
              "input_characters": len(text), "input_tokens": int(inputs["input_ids"].shape[-1]),
              "output_tokens": 0, **metadata}
    if stage is not None:
        result.update(stage=stage, probabilities=distributions[stage],
                      decision_schema="robotwin-hierarchical-ibs-v1",
                      score_semantics="categorical model scores, not task-success probabilities",
                      inference="one forward; one conditional answer slot; no generated tokens")
    elif control:
        result.update(distributions=distributions, decision_schema="robotwin-control-v1",
                      inference="one forward; four answer slots; no generated tokens")
    else:
        result.update(probabilities=distributions["replan"], evidence_probabilities=distributions["evidence"])
    return result


def create_app(model, metadata, temperature, torch, Example, Q):
    """Build both endpoints around the same frozen model instance."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    app = FastAPI()
    # FastAPI's synchronous endpoints use a threadpool even with one uvicorn
    # worker. Protect the shared tokenizer/processor as well as the forward.
    inference_lock = threading.Lock()

    class ControlRequest(BaseModel):
        state: dict
        image_base64: str = Field(max_length=6_000_000)
        context_format: str = "full-v1"

    class Request(ControlRequest):
        question: str = Field(max_length=2000)
        options: dict[str, str]

    class HierarchicalRequest(ControlRequest):
        stage: str = Field(max_length=1)

    @app.get("/health")
    def health():
        return {"ready": True, **metadata, "control_endpoint": "/decide-control",
                "control_schema": "robotwin-control-v1", "control_slots": [item[0] for item in CONTROL_QUESTIONS],
                "control_candidates": {name: [key for key, _ in choices] for name, _, choices in CONTROL_QUESTIONS},
                "hierarchical_endpoint": "/decide-hierarchical",
                "hierarchical_schema": "robotwin-hierarchical-ibs-v1",
                "hierarchical_inference": "one forward per requested stage; caller sequences I, B, VLA, S",
                "hierarchical_candidates": {name: [key for key, _ in choices]
                                             for name, (_, choices) in STAGE_QUESTIONS.items()}}

    def answer(request, *, control=False, stage=None):
        try:
            with inference_lock:
                return run_decision(request, model, metadata, temperature, torch, Example, Q,
                                    control=control, stage=stage)
        except (ValueError, TypeError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/decide")
    def decide(request: Request):
        return answer(request)

    @app.post("/decide-control")
    def decide_control(request: ControlRequest):
        return answer(request, control=True)

    @app.post("/decide-hierarchical")
    def decide_hierarchical(request: HierarchicalRequest):
        if request.stage not in STAGE_QUESTIONS:
            raise HTTPException(422, "Expected hierarchical stage I, B or S")
        return answer(request, stage=request.stage)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--revision", required=True, help="Pinned HF commit recorded by preparation")
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--port", type=int, default=8016)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--temperature", type=float, default=1.)
    args = parser.parse_args()
    if not args.model.is_dir() or not .05 <= args.temperature <= 10:
        parser.error("A local model directory and valid temperature are required")
    import torch
    import uvicorn
    from decider.vision import VisionDecisionModel
    from decider.infer import Example, Q

    torch.manual_seed(7)
    model = VisionDecisionModel(str(args.model), grad_ckpt=False).to(args.device).eval()
    metadata = {"model": "Mapika/decider-2b-vision", "revision": args.revision,
                "code_revision": args.code_revision, "device": args.device,
                "temperature": args.temperature, "calibrated_for_robotics": False,
                "inference": "one forward; two answer slots; no generated tokens"}

    app = create_app(model, metadata, args.temperature, torch, Example, Q)
    # A single worker prevents simultaneous requests from competing on the same model.
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
