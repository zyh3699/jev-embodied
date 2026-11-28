import base64
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from test_robotwin_mechanism_services import FakeTorch, FakeTensor, FakeExample, FakeQ
from embodied_jev.robotwin_hierarchical import STAGE_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hierarchical_decider_service", ROOT / "scripts/serve_decider_vision.py")
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)


class Model:
    def __init__(self, too_few=False):
        self.calls, self.prepared, self.too_few = 0, [], too_few
    def prepare(self, examples, **kwargs):
        self.prepared.append(examples)
        return {"input_ids": np.zeros((1, 11), dtype=np.int64)}
    def slot_logits(self, inputs):
        self.calls += 1
        n = len(self.prepared[-1][0][1].qs[0].options)
        values = np.full((1, 10), 1000.)
        values[0, :n] = np.arange(n)
        return FakeTensor(values[:, :2] if self.too_few else values)


def request(stage="S", **updates):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    values = {"stage": stage, "state": {"task": "move", "remaining_steps": 50,
              "selected_replan": True, "selected_solver_steps": 5, "queue_source": "new_prediction",
              "next_actions": [[.1234] * 14]}, "image_base64": base64.b64encode(buffer.getvalue()).decode(),
              "context_format": "compact-v2"}
    values.update(updates)
    return SimpleNamespace(**values)


class HierarchicalServiceTests(unittest.TestCase):
    def run_request(self, value=None, model=None):
        value, model = value or request(), model or Model()
        result = service.run_decision(value, model, {"revision": "weights", "code_revision": "source"},
                                      1., FakeTorch, FakeExample, FakeQ, stage=value.stage)
        return model, result

    def test_one_conditional_slot_all_explicit_candidates_and_no_unused_logits(self):
        for stage, options in STAGE_OPTIONS.items():
            model, result = self.run_request(request(stage))
            self.assertEqual(model.calls, 1)
            self.assertEqual(len(model.prepared[0][0][1].qs), 1)
            self.assertEqual(len(model.prepared[0][0][1].qs[0].options), len(options))
            self.assertEqual(list(result["probabilities"]), list(options))
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.)
            self.assertGreater(result["probabilities"]["uncertain"], .5)
            self.assertEqual(result["output_tokens"], 0)
            self.assertEqual(result["revision"], "weights")
            self.assertIn("not task-success probabilities", result["score_semantics"])

    def test_selected_queue_conditioning_reaches_prompt_unchanged(self):
        value = request()
        model, _ = self.run_request(value)
        example = model.prepared[0][0][1]
        self.assertEqual(json.loads(example.context), value.state)
        self.assertIn("SELECTED action queue", example.qs[0].text)
        self.assertIn("not action length or solver iterations", example.qs[0].text)

    def test_invalid_stage_and_oracle_evidence_rejected_before_forward(self):
        for value in (request("X"), request(state={"success": True}), request(state={"seed": 42}),
                      request(state={"future": "hidden"})):
            model = Model()
            with self.assertRaises(ValueError):
                self.run_request(value, model)
            self.assertEqual(model.calls, 0)

    def test_every_candidate_requires_a_logit(self):
        with self.assertRaisesRegex(ValueError, "decision slots"):
            self.run_request(request("S"), Model(too_few=True))

    def test_route_registration_and_health_include_new_endpoint(self):
        class App:
            def __init__(self):
                self.routes = {}
            def route(self, method, path):
                def register(function):
                    self.routes[method, path] = function
                    return function
                return register
            def get(self, path):
                return self.route("GET", path)
            def post(self, path):
                return self.route("POST", path)
        class Error(Exception):
            def __init__(self, status, detail):
                self.status_code = status
        modules = {"fastapi": SimpleNamespace(FastAPI=App, HTTPException=Error),
                   "pydantic": SimpleNamespace(BaseModel=type("BaseModel", (), {}), Field=lambda **kwargs: None)}
        with patch.dict("sys.modules", modules):
            app = service.create_app(Model(), {}, 1., FakeTorch, FakeExample, FakeQ)
        self.assertIn(("POST", "/decide"), app.routes)
        self.assertIn(("POST", "/decide-control"), app.routes)
        result = app.routes["POST", "/decide-hierarchical"](request())
        self.assertEqual(result["stage"], "S")
        health = app.routes["GET", "/health"]()
        self.assertEqual(health["hierarchical_candidates"]["S"], list(STAGE_OPTIONS["S"]))
        with self.assertRaises(Error):
            app.routes["POST", "/decide-hierarchical"](request("X"))


if __name__ == "__main__":
    unittest.main()
