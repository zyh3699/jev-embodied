import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from embodied_jev.adaptive_policy import (ActionQueue, compare_image, gate_decision,
                                         public_state, validate_distribution)
from embodied_jev.adaptive_compare import run_episode, summarize


def observation(step=0):
    out = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(out, format="PNG")
    pixels = out.getvalue()
    packet = {"encoding": "png", "data": base64.b64encode(pixels).decode(),
              "sha256": hashlib.sha256(pixels).hexdigest()}
    return {"step": step, "state": [step * .001, 0, .3, 0, 0, 0, .04, -.04],
            "prompt": "Move the object", "images": {"external": packet, "wrist": packet},
            "success": True, "private_object_pose": [99, 99, 99]}


class FakeWorker:
    def __init__(self, *args):
        self.step = 0
    def request(self, request, **kwargs):
        if request["command"] == "step":
            self.step += 1
        return {"metadata": {}, "policy_input": observation(self.step),
                "success": self.step >= 15, "truncated": False}
    def close(self):
        pass


class FakePi:
    def __init__(self, *args):
        pass
    def infer(self, observation):
        return [[.01, 0, 0, 0, 0, 0, -1] for _ in range(20)], 1., {}


class FakeGate:
    fail = False
    def __init__(self, *args, **kwargs):
        pass
    def health(self):
        return {"ready": True}
    def choose(self, state, image):
        if self.fail:
            raise TimeoutError("gate unavailable")
        assert "private_object_pose" not in json.dumps(state)
        assert '"success"' not in json.dumps(state)
        return {"probabilities": {"continue": .95, "replan": .05},
                "evidence_probabilities": {"sufficient": .95, "uncertain": .05},
                "input_tokens": 10}
    def close(self):
        pass


class AdaptiveTests(unittest.TestCase):
    def test_queue_preserves_exact_unclipped_vla_actions_and_caps_horizon(self):
        queue = ActionQueue(10)
        actions = [[1.2, 0, 0, 0, 0, 0, -1] for _ in range(20)]
        queue.replace(actions)
        self.assertEqual(queue.remaining, 10)
        self.assertEqual(queue.take(5), actions[:5])
        self.assertEqual(queue.cursor, 5)
        queue.replace(actions)
        self.assertEqual(queue.cursor, 0)
        self.assertEqual(queue.generation, 2)
        with self.assertRaises(ValueError):
            queue.replace([[True] * 7])

    def test_uncertain_or_invalid_probabilities_never_authorize_reuse(self):
        answer = {"probabilities": {"continue": .95, "replan": .05},
                  "evidence_probabilities": {"sufficient": .1, "uncertain": .9}}
        self.assertEqual(gate_decision(answer), "replan")
        for values in ({"continue": 1., "replan": 1.}, {"continue": float("nan"), "replan": 0.}):
            with self.assertRaises(ValueError):
                validate_distribution(values, ("continue", "replan"))

    def test_model_state_allowlist_and_single_image_montage(self):
        reference = observation()
        current = observation(5)
        queue = ActionQueue(20)
        queue.replace([[0.] * 7] * 20)
        queue.take(5)
        state = public_state(reference, current, queue, 5, [])
        self.assertNotIn("success", state)
        self.assertNotIn("private_object_pose", state)
        self.assertEqual(len(state["next_actions"]), 5)
        self.assertEqual(Image.open(io.BytesIO(compare_image(reference, current))).size, (448, 496))

    def _episode(self, mode):
        args = SimpleNamespace(worker_python="unused", max_steps=20, settle_steps=0,
            pi05_host="localhost", pi05_port=8000, gate_url="http://127.0.0.1:8016",
            gate_timeout=1, max_plan_steps=20, prefix_steps=5, timeout=30, tile_size=224,
            visual_threshold=.03, continue_threshold=.8, evidence_threshold=.8)
        with tempfile.TemporaryDirectory() as root:
            return run_episode(args, {"id": "case"}, mode, Path(root) / "episode")

    @patch("embodied_jev.adaptive_compare.Worker", FakeWorker)
    @patch("embodied_jev.adaptive_compare.Pi05Client", FakePi)
    @patch("embodied_jev.adaptive_compare.VisionGateClient", FakeGate)
    def test_closed_loop_reuse_and_shadow_have_different_action_authority(self):
        fixed = self._episode("pi05-fixed")
        adaptive = self._episode("pi05-decider")
        shadow = self._episode("pi05-shadow")
        self.assertTrue(all(row["success"] for row in (fixed, adaptive, shadow)))
        self.assertEqual(fixed["initial_fingerprint"], adaptive["initial_fingerprint"])
        self.assertEqual(fixed["pi05_calls"], 3)
        self.assertEqual(adaptive["pi05_calls"], 1)
        self.assertEqual(adaptive["reused_steps"], 10)
        self.assertEqual(shadow["pi05_calls"], fixed["pi05_calls"])
        self.assertEqual(shadow["reused_steps"], 0)
        self.assertEqual(shadow["gate_calls"], 2)

    @patch("embodied_jev.adaptive_compare.Worker", FakeWorker)
    @patch("embodied_jev.adaptive_compare.Pi05Client", FakePi)
    @patch("embodied_jev.adaptive_compare.VisionGateClient", FakeGate)
    def test_gate_timeout_replans_and_is_not_reported_as_model_success(self):
        with patch.object(FakeGate, "fail", True):
            row = self._episode("pi05-decider")
        self.assertEqual(row["pi05_calls"], 3)
        self.assertEqual(row["reused_steps"], 0)
        self.assertEqual(len(row["gate_errors"]), 2)
        summary = summarize([row], [row["mode"]], 2)[row["mode"]]
        self.assertEqual(summary["gate_errors"], 2)
        self.assertFalse(summary["complete"])


if __name__ == "__main__":
    unittest.main()
