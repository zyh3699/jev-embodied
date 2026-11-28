"""CPU-only service contract tests; no OpenPI/Decider weights or GPU required."""
import base64
import contextlib
from dataclasses import dataclass
import functools
import importlib.util
import inspect
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pi05 = script("serve_robotwin_pi05")
decider = script("serve_decider_vision")


class PendingActions:
    def __init__(self):
        self.completed = False

    def block_until_ready(self):
        self.completed = True
        return self


class FakeOpenPiPolicy:
    """The real pinned infer signature, with the same kwargs forwarding path."""
    def __init__(self):
        self._sample_kwargs = {"num_steps": np.int32(10)}
        self.calls = []
        self.actions = PendingActions()
        self.fail = False

    def _sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        self.calls.append({"num_steps": num_steps, "noise": noise, "observation": observation,
                           "solver_iterations": len(range(int(num_steps)))})
        return self.actions

    def infer(self, observation, *, noise=None):
        if self.fail:
            raise RuntimeError("sampler failed")
        return {"actions": self._sample_actions(None, observation, **{**self._sample_kwargs, "noise": noise})}


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape

    def __getitem__(self, key):
        return FakeTensor(self.values[key])

    def __truediv__(self, scalar):
        return FakeTensor(self.values / scalar)

    def cpu(self):
        return self

    def tolist(self):
        return self.values.tolist()


class FakeTorch:
    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()

    @staticmethod
    def softmax(tensor, axis):
        values = tensor.values - tensor.values.max(axis=axis, keepdims=True)
        exponentials = np.exp(values)
        return FakeTensor(exponentials / exponentials.sum(axis=axis, keepdims=True))


@dataclass
class FakeQ:
    text: str
    options: list
    gold: int = 0


@dataclass
class FakeExample:
    context: str
    qs: list


class FakeDecider:
    def __init__(self, wrong_slots=False, invalid=False):
        self.prepared = []
        self.forward_calls = 0
        self.wrong_slots = wrong_slots
        self.invalid = invalid

    def prepare(self, examples, **kwargs):
        self.prepared.append((examples, kwargs))
        return {"input_ids": np.zeros((1, 37), dtype=np.int64)}

    def slot_logits(self, inputs):
        self.forward_calls += 1
        slots = len(self.prepared[-1][0][0][1].qs) - int(self.wrong_slots)
        # Large unused logits must not affect each binary candidate distribution.
        logits = np.full((slots, 255), 1000.)
        for index in range(slots):
            logits[index, :2] = [index + 1., 0.]
        if self.invalid:
            logits[0, 0] = float("nan")
        return FakeTensor(logits)


def decision_request(**changes):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    values = {"state": {"remaining_steps": 0, "task": "move the object"},
              "image_base64": base64.b64encode(buffer.getvalue()).decode(),
              "context_format": "compact-v2", "question": "Continue or replan?",
              "options": {"continue": "Continue", "replan": "Replan"}}
    values.update(changes)
    return SimpleNamespace(**values)


class FlowServiceTests(unittest.TestCase):
    def test_per_request_steps_reach_real_sampler_without_copying_policy_or_noise(self):
        native = FakeOpenPiPolicy()
        adapter = pi05.FlowStepPolicy(native, scalar_type=np.int32)
        previous = native._sample_kwargs
        noise, observation = object(), {"state": [0.] * 14}
        for count in (5, 10, 5):
            result = adapter.infer(observation, noise=noise, num_steps=count)
            self.assertIs(adapter.policy, native)
            self.assertIs(result["actions"], native.actions)
            self.assertTrue(native.actions.completed)
            self.assertIs(native._sample_kwargs, previous)
            self.assertIs(native.calls[-1]["noise"], noise)
            self.assertIs(native.calls[-1]["observation"], observation)
            self.assertIsInstance(native.calls[-1]["num_steps"], np.int32)
            self.assertEqual(native.calls[-1]["solver_iterations"], count)
        adapter.infer(observation, noise=noise)
        self.assertEqual(native.calls[-1]["solver_iterations"], 10)

    def test_invalid_counts_are_rejected_before_any_sampler_call(self):
        native = FakeOpenPiPolicy()
        adapter = pi05.FlowStepPolicy(native)
        for invalid in (True, False, None, 0, 4, 6, 20, 5., "5", [], {}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                adapter.infer({}, noise=None, num_steps=invalid)
        self.assertEqual(native.calls, [])

    def test_failure_restores_kwargs_and_never_retries_default_sampler(self):
        native = FakeOpenPiPolicy()
        adapter = pi05.FlowStepPolicy(native)
        previous = native._sample_kwargs
        native.fail = True
        with self.assertRaisesRegex(RuntimeError, "sampler failed"):
            adapter.infer({}, noise=None, num_steps=5)
        self.assertIs(native._sample_kwargs, previous)
        self.assertEqual(native.calls, [])

    def test_unsupported_upstream_contract_fails_at_startup(self):
        for native in (SimpleNamespace(), SimpleNamespace(_sample_kwargs={}, _sample_actions=lambda: None)):
            with self.subTest(native=native), self.assertRaises(TypeError):
                pi05.FlowStepPolicy(native)

    def test_upstream_style_wraps_preserves_num_steps_for_signature_check(self):
        native = FakeOpenPiPolicy()
        sampler = native._sample_actions
        # Matches pinned nnx_utils.module_jit's outer wrapper. No actual JAX
        # compilation is claimed by this dependency-free signature test.
        @functools.wraps(sampler)
        def wrapper(*args, **kwargs):
            return sampler(*args, **kwargs)
        native._sample_actions = wrapper
        self.assertIn("num_steps", inspect.signature(wrapper).parameters)
        self.assertEqual(str(inspect.signature(wrapper, follow_wrapped=False)), "(*args, **kwargs)")
        pi05.FlowStepPolicy(native).infer({}, noise=None, num_steps=5)
        self.assertEqual(native.calls[-1]["solver_iterations"], 5)

    def request(self, observation):
        calls, responses = [], []
        def infer_request(obs, count):
            calls.append((obs, count))
            return {"actions": [[0.] * 14] * 50, "num_steps": count, "horizon": 50}
        handler = object.__new__(pi05.create_handler(infer_request, {"allowed_num_steps": [5, 10]}))
        data = json.dumps(observation).encode()
        handler.path, handler.headers = "/infer", {"Content-Length": str(len(data))}
        handler.rfile = io.BytesIO(data)
        handler.send_json = lambda value, status=200: responses.append((status, value))
        handler.do_POST()
        return calls, responses

    def test_http_transport_preserves_default_and_echoes_selected_count_and_horizon(self):
        for payload, expected in (({}, 10), ({"num_steps": 5}, 5), ({"num_steps": 10}, 10)):
            calls, responses = self.request(payload)
            self.assertEqual(calls[0][1], expected)
            self.assertEqual(responses[0][0], 200)
            self.assertEqual(responses[0][1]["num_steps"], expected)
            self.assertEqual(responses[0][1]["horizon"], 50)
            self.assertEqual(len(responses[0][1]["actions"]), 50)

    def test_http_transport_rejects_non_integer_and_out_of_allowlist_values(self):
        for invalid in (True, False, 5., "5", None, 1, 20):
            calls, responses = self.request({"num_steps": invalid})
            self.assertEqual(calls, [])
            self.assertEqual(responses[0][0], 422)


class DeciderServiceTests(unittest.TestCase):
    def run_request(self, request=None, model=None, control=True):
        model = model or FakeDecider()
        result = decider.run_decision(request or decision_request(), model,
                                      {"revision": "weights-pin", "code_revision": "source-pin"},
                                      1., FakeTorch, FakeExample, FakeQ, control=control)
        return model, result

    def test_control_uses_one_forward_four_binary_slots_and_fixed_candidate_order(self):
        model, result = self.run_request()
        self.assertEqual(model.forward_calls, 1)
        self.assertEqual(len(model.prepared), 1)
        example = model.prepared[0][0][0][1]
        self.assertEqual([len(question.options) for question in example.qs], [2] * 4)
        self.assertEqual(list(result["distributions"]), ["replan", "interval", "compute", "evidence"])
        self.assertEqual([list(values) for values in result["distributions"].values()],
                         [["continue", "replan"], ["check_10", "check_40"],
                          ["steps_5", "steps_10"], ["sufficient", "uncertain"]])
        for index, values in enumerate(result["distributions"].values()):
            self.assertAlmostEqual(sum(values.values()), 1.)
            self.assertAlmostEqual(next(iter(values.values())), 1. / (1. + np.exp(-(index + 1))))
        self.assertEqual(result["input_tokens"], 37)
        self.assertEqual(result["output_tokens"], 0)
        self.assertEqual(result["revision"], "weights-pin")
        self.assertEqual(result["code_revision"], "source-pin")
        self.assertIn("four answer slots", result["inference"])
        self.assertAlmostEqual(result["forward_seconds"], result["preprocess_seconds"] + result["model_seconds"])

    def test_endpoint_registration_routes_to_control_or_legacy_forward_and_advertises_schema(self):
        class FakeApp:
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
        class FakeBaseModel:
            pass
        class FakeHTTPException(Exception):
            def __init__(self, status, detail):
                self.status_code, self.detail = status, detail
        # Exercise route wiring without installing a local web stack. The
        # production Pydantic/FastAPI versions live in the isolated gate venv.
        modules = {"fastapi": SimpleNamespace(FastAPI=FakeApp, HTTPException=FakeHTTPException),
                   "pydantic": SimpleNamespace(BaseModel=FakeBaseModel, Field=lambda **kwargs: None)}
        model = FakeDecider()
        with patch.dict("sys.modules", modules):
            app = decider.create_app(model, {"revision": "pin"}, 1., FakeTorch, FakeExample, FakeQ)
        health = app.routes["GET", "/health"]()
        self.assertEqual(health["control_endpoint"], "/decide-control")
        self.assertEqual(health["control_slots"], ["replan", "interval", "compute", "evidence"])
        result = app.routes["POST", "/decide-control"](decision_request())
        self.assertEqual(len(result["distributions"]), 4)
        legacy = app.routes["POST", "/decide"](decision_request())
        self.assertIn("probabilities", legacy)
        self.assertNotIn("distributions", legacy)
        with self.assertRaises(FakeHTTPException) as raised:
            app.routes["POST", "/decide-control"](decision_request(state={"success": True}))
        self.assertEqual(raised.exception.status_code, 422)

    def test_control_prompt_distinguishes_empty_queue_interval_and_solver_horizon(self):
        model, _ = self.run_request()
        questions = model.prepared[0][0][0][1].qs
        self.assertIn("continue is unavailable", questions[0].text)
        self.assertIn("control steps", questions[1].text)
        self.assertIn("next JEV-check interval", questions[1].text)
        self.assertIn("50-action horizon", questions[2].text)
        self.assertIn("not the action length", questions[2].text)
        for question in questions[:3]:
            self.assertIn("task success", question.text)
            self.assertIn("computational waiting time", question.text)
        self.assertIn("earlier", questions[1].text)
        self.assertIn("saves JEV calls", questions[1].text)
        self.assertIn("fewer solver updates", questions[2].text)
        self.assertIn("do not guarantee", questions[2].text)

    def test_control_does_not_use_client_supplied_questions_or_options(self):
        model, _ = self.run_request(decision_request(question="LEAKED_QUESTION", options={"bad": "LEAKED_OPTION"}))
        text = repr(model.prepared[0][0][0][1])
        self.assertNotIn("LEAKED", text)

    def test_control_evidence_allowlist_rejects_evaluation_fields(self):
        for field in ("success", "reward", "future", "expert", "object_pose", "case_id", "seed"):
            model = FakeDecider()
            request = decision_request(state={"remaining_steps": 0, field: "hidden"})
            with self.assertRaisesRegex(ValueError, "Unknown control evidence fields"):
                self.run_request(request, model=model)
            self.assertEqual(model.forward_calls, 0)

    def test_control_preserves_robot_contract_and_new_schedule_evidence(self):
        state = {"remaining_steps": 50, "queue_empty": False, "control_step": 10,
                 "last_solver_steps": 5, "action_horizon": 50,
                 "robot_dimension_info": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
                 "action_contract": "native", "image_layout": "three cameras",
                 "next_actions": [[0.] * 14], "recent_executed_actions": [],
                 "recent_row_fields": ["action", "state_delta"],
                 "context_format": "compact-v2", "numeric_precision": "four significant digits"}
        model, _ = self.run_request(decision_request(state=state))
        self.assertEqual(json.loads(model.prepared[0][0][0][1].context), state)

    def test_legacy_decide_remains_two_slots_and_keeps_incoming_option_order(self):
        request = decision_request(options={"replan": "Replan first", "continue": "Continue second"})
        model, result = self.run_request(request, control=False)
        self.assertEqual(model.forward_calls, 1)
        self.assertEqual(len(model.prepared[0][0][0][1].qs), 2)
        self.assertEqual(list(result["probabilities"]), ["replan", "continue"])
        self.assertEqual(list(result["evidence_probabilities"]), ["sufficient", "uncertain"])
        self.assertNotIn("distributions", result)

    def test_legacy_rejects_other_candidates_and_both_routes_check_context_and_slots(self):
        with self.assertRaisesRegex(ValueError, "Expected continue"):
            self.run_request(decision_request(options={"wrong": "wrong"}), control=False)
        for control in (False, True):
            with self.assertRaisesRegex(ValueError, "Unknown gate context"):
                self.run_request(decision_request(context_format="unknown"), control=control)
            with self.assertRaisesRegex(ValueError, "decision slots"):
                self.run_request(model=FakeDecider(wrong_slots=True), control=control)
            with self.assertRaisesRegex(ValueError, "Invalid model probabilities"):
                self.run_request(model=FakeDecider(invalid=True), control=control)

    def test_invalid_image_or_nonfinite_evidence_is_rejected_before_forward(self):
        for request in (decision_request(image_base64="not-base64"),
                        decision_request(state={"remaining_steps": float("nan")})):
            model = FakeDecider()
            with self.assertRaises(ValueError):
                self.run_request(request, model=model)
            self.assertEqual(model.forward_calls, 0)


if __name__ == "__main__":
    unittest.main()
