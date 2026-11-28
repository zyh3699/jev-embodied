import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embodied_jev import robotwin_compare as compare
from embodied_jev.robotwin_protocol import action_chunk, encode_image, fingerprint, gate_state, sampling_seed

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dlc_robotwin", ROOT / "scripts/dlc_robotwin.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def observation():
    import numpy as np
    packet = encode_image(np.zeros((4, 4, 3), dtype=np.uint8))
    return {"state": [0.] * 14, "prompt": "test", "images": {key: packet for key in compare.CAMERAS}}


class FakeWorker:
    actions = []
    terminal_step = 30
    step_limit = 100
    def __init__(self):
        self.count = 0
    def request(self, message, **unused):
        obs = observation()
        if message["command"] == "reset":
            return {"ok": True, "observation": obs, "robot_info": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
                    "dimension": 14, "step_limit": self.step_limit, "success": False, "terminal": False}
        self.count += 1
        self.actions.append(message["action"])
        return {"ok": True, "observation": obs, "success": self.count == self.terminal_step,
                "terminal": self.count == self.terminal_step}
    def close(self):
        pass


class FakeClient:
    calls = 0
    def __init__(self, **unused):
        pass
    def get(self, *unused):
        return SimpleNamespace(json=lambda: {"dimension": 14})
    def post(self, *unused, **kwargs):
        FakeClient.calls += 1
        actions = [[float(i)] * 14 for i in range(50)]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"actions": actions})
    def close(self):
        pass


class FakeGate:
    fail = False
    calls = 0
    def __init__(self, *unused, **kwargs):
        pass
    def choose(self, state, image):
        FakeGate.calls += 1
        if self.fail:
            raise ValueError("test gate error")
        return {"probabilities": {"continue": .9, "replan": .1},
                "evidence_probabilities": {"sufficient": .9, "uncertain": .1}}
    def health(self):
        return {"ready": True, "model": "fake gate"}
    def close(self):
        pass


class RoboTwinPolicyTests(unittest.TestCase):
    def setUp(self):
        FakeClient.calls = 0
        FakeWorker.actions = []
        FakeWorker.terminal_step = 30
        FakeWorker.step_limit = 100
        FakeGate.fail = False
        FakeGate.calls = 0

    def run_mode(self, mode, expected=None, case=None, max_steps=50):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(pi05_url="local", gate_url="local", prefix=10, max_steps=max_steps,
                                   episode_timeout=100, continue_threshold=.55, evidence_threshold=.65,
                                   sparse_interval=8, warmup=False)
            with patch.object(compare, "worker", side_effect=lambda *a: FakeWorker()), \
                    patch.object(compare.httpx, "Client", FakeClient), \
                    patch.object(compare, "VisionGateClient", FakeGate), \
                    patch.object(compare, "save_media"):
                return compare.episode(args, case or {"id": "paired", "task": "test", "seed": 7}, mode,
                                       Path(temporary) / "episode", expected)

    def test_checkpoint_replay_uses_exact_source_steps_not_its_own_opportunity_counter(self):
        FakeWorker.terminal_step, FakeWorker.step_limit = 200, 300
        case = {"id": "test-7", "task": "test", "seed": 7, "checkpoint_steps": [10, 110],
                "reference_steps": 200, "native_step_limit": 300,
                "expected_initial_fingerprint": fingerprint(observation())}
        row = self.run_mode("pi05-checkpoint-replan", case=case, max_steps=200)
        self.assertTrue(row["success"])
        self.assertEqual((row["vla_calls"], row["gate_calls"], FakeGate.calls), (5, 0, 0))
        self.assertEqual(row["executed_reference_checkpoints"], [10, 110])
        calls = [e["step"] for e in row["events"] if "new_prediction" in e]
        self.assertEqual(calls, [0, 10, 60, 110, 160])
        self.assertNotIn(100, calls)
        # At 110 the scheduled check and queue exhaustion produce ONE request.
        self.assertEqual(next(e for e in row["events"] if e["step"] == 110)["reason"],
                         "reference_checkpoint_and_queue_exhausted")

    def test_checkpoint_replay_preserves_native_action_values(self):
        case = {"id": "test-7", "task": "test", "seed": 7, "checkpoint_steps": [10],
                "reference_steps": 20, "native_step_limit": 100,
                "expected_initial_fingerprint": fingerprint(observation())}
        row = self.run_mode("pi05-checkpoint-replan", case=case)
        self.assertEqual(FakeWorker.actions, [[float(i)] * 14 for i in [*range(10), *range(20)]])
        self.assertEqual(row["steps_after_reference_end"], 10)
        self.assertEqual(FakeGate.calls, 0)

    def test_checkpoint_replay_rejects_reference_initial_state_mismatch(self):
        case = {"id": "test-7", "task": "test", "seed": 7, "checkpoint_steps": [10],
                "reference_steps": 20, "native_step_limit": 100,
                "expected_initial_fingerprint": "wrong"}
        row = self.run_mode("pi05-checkpoint-replan", case=case)
        self.assertEqual(row["status"], "setup_error")
        self.assertEqual(row["vla_calls"], 0)

    def test_checkpoint_replay_never_executes_checks_after_its_own_terminal(self):
        case = {"id": "test-7", "task": "test", "seed": 7, "checkpoint_steps": [10, 90],
                "reference_steps": 100, "native_step_limit": 100}
        row = self.run_mode("pi05-checkpoint-replan", case=case)
        self.assertEqual(row["executed_reference_checkpoints"], [10])
        self.assertEqual(row["vla_calls"], 2)

    def test_native_executes_original_prediction_without_replanning(self):
        row = self.run_mode("pi05-native")
        self.assertTrue(row["success"])
        self.assertEqual(row["vla_calls"], 1)
        self.assertEqual(row["gate_calls"], 0)
        self.assertEqual(FakeWorker.actions, [[float(i)] * 14 for i in range(30)])

    def test_short_replans_each_prefix(self):
        row = self.run_mode("pi05-short")
        self.assertEqual(row["vla_calls"], 3)
        self.assertEqual(row["gate_calls"], 0)

    def test_compact_reuses_unchanged_native_actions(self):
        row = self.run_mode("pi05-decider-compact")
        self.assertEqual((row["vla_calls"], row["gate_calls"]), (1, 2))
        self.assertEqual(FakeWorker.actions, [[float(i)] * 14 for i in range(30)])

    def test_sparse_unreviewed_steps_are_not_called_gate_decisions(self):
        row = self.run_mode("pi05-decider-sparse")
        self.assertEqual(row["gate_calls"], 1)
        self.assertEqual(row["unaudited_reused_steps"], 10)

    def test_random_control_continue_preserves_native_actions_without_gate(self):
        with patch.object(compare, "random_replan", return_value=False):
            row = self.run_mode("pi05-random-sparse")
        self.assertTrue(row["success"])
        self.assertEqual((row["vla_calls"], row["gate_calls"]), (1, 0))
        self.assertEqual(FakeWorker.actions, [[float(i)] * 14 for i in range(30)])

    def test_random_control_replans_only_on_sparse_schedule(self):
        with patch.object(compare, "random_replan", return_value=True):
            row = self.run_mode("pi05-random-sparse")
        self.assertEqual((row["vla_calls"], row["gate_calls"]), (2, 0))
        self.assertEqual(FakeWorker.actions, [[float(i)] * 14 for i in [*range(10), *range(20)]])

    def test_gate_error_falls_back_to_short_without_future_gate_calls(self):
        FakeGate.fail = True
        row = self.run_mode("pi05-decider-compact")
        self.assertEqual((row["vla_calls"], row["gate_calls"]), (3, 1))
        self.assertEqual(len(row["gate_errors"]), 1)

    def test_paired_initial_mismatch_is_not_a_policy_failure(self):
        row = self.run_mode("pi05-native", expected="wrong-fingerprint")
        self.assertEqual(row["status"], "setup_error")
        self.assertIsNone(row["success"])
        self.assertEqual(row["steps"], 0)

    def test_actions_accept_arbitrary_contract_dimensions_but_no_bad_values(self):
        self.assertEqual(action_chunk([[.1] * 14], 14), [[.1] * 14])
        for row in ([.1] * 7, [False] * 14, [float("nan")] * 14):
            with self.assertRaises(ValueError):
                action_chunk([row], 14)

    def test_evidence_allowlist_does_not_leak_evaluator_fields(self):
        obs = {**observation(), "success": True, "object_pose": [1, 2, 3], "expert": "hidden"}
        state = gate_state(obs, obs, [[0.] * 14] * 50, 10, 10, [], {})
        text = json.dumps(state)
        self.assertNotIn("object_pose", text)
        self.assertNotIn("expert", text)
        self.assertNotIn('"success"', text)

    def test_sampling_noise_is_mode_independent_and_prediction_specific(self):
        self.assertEqual(sampling_seed("case-7", 0), sampling_seed("case-7", 0))
        self.assertNotEqual(sampling_seed("case-7", 0), sampling_seed("case-7", 1))

    def test_existing_unknown_task_project_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(launcher, "Path") as path:
            target = Path(temporary)
            (target / "user-file").write_text("preserve")
            path.return_value = target
            with self.assertRaisesRegex(ValueError, "Existing"):
                launcher.restore_project({"project_sha256": "expected"})
            self.assertEqual((target / "user-file").read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
