import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from embodied_jev import robotwin_mechanism_compare as runner
from embodied_jev.robotwin_mechanism import MODE_SPECS, noise_seed
from embodied_jev.robotwin_protocol import CAMERAS, encode_image


def observation():
    packet = encode_image(np.zeros((4, 4, 3), dtype=np.uint8))
    return {"prompt": "Move the object", "state": [0.] * 14, "images": {key: packet for key in CAMERAS}}


class FakeWorker:
    executed = []
    terminal_step = 110
    def __init__(self):
        self.steps = 0
    def request(self, value, **kwargs):
        if value["command"] == "reset":
            return {"observation": observation(), "robot_info": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
                    "dimension": 14, "step_limit": 200, "success": False}
        self.steps += 1
        self.executed.append(value["action"])
        return {"observation": observation(), "success": self.steps == self.terminal_step,
                "terminal": self.steps == self.terminal_step}
    def close(self):
        pass


class FakeClient:
    requests = []
    bad_echo = False
    def __init__(self, **kwargs):
        pass
    def get(self, *args):
        return SimpleNamespace(json=lambda: {"dimension": 14, "native_horizon": 50})
    def post(self, url, *, json):
        self.requests.append(json)
        result = {"actions": [[float(i)] * 14 for i in range(50)],
                  "num_steps": 99 if self.bad_echo else json["num_steps"], "model_seconds": .1}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: result)
    def close(self):
        pass


class FakeGate:
    states = []
    fail = False
    interval = 40
    solver = 5
    replan = False
    def __init__(self, *args, **kwargs):
        pass
    def health(self):
        return {"ready": True}
    def choose(self, state, image):
        self.states.append(state)
        if self.fail:
            raise ValueError("bad model response")
        return {"distributions": {
            "replan": {"continue": .1 if self.replan else .9, "replan": .9 if self.replan else .1},
            "interval": {"check_10": .9 if self.interval == 10 else .1, "check_40": .1 if self.interval == 10 else .9},
            "compute": {"steps_5": .9 if self.solver == 5 else .1, "steps_10": .1 if self.solver == 5 else .9},
            "evidence": {"sufficient": .9, "uncertain": .1}}}
    def close(self):
        pass


class MechanismRunnerTests(unittest.TestCase):
    def setUp(self):
        FakeClient.requests, FakeWorker.executed, FakeGate.states = [], [], []
        FakeClient.bad_echo = FakeGate.fail = FakeGate.replan = False
        FakeGate.interval, FakeGate.solver = 40, 5
        FakeWorker.terminal_step = 110

    def run_mode(self, mode, expected=None, warmup=False):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(worker_python="fake", pi05_url="local", gate_url="local", warmup=warmup,
                                   max_steps=0, episode_timeout=100, continue_threshold=.55, evidence_threshold=.65)
            with patch.object(runner, "worker", side_effect=lambda *args: FakeWorker()), \
                    patch.object(runner.httpx, "Client", FakeClient), \
                    patch.object(runner, "MechanismGateClient", FakeGate), \
                    patch.object(runner, "save_media"):
                return runner.episode(args, {"id": "test-2000", "task": "test", "seed": 2000}, mode,
                                      Path(tmp) / "episode", expected)

    def test_native_keeps_upstream_fifty_actions(self):
        row = self.run_mode("pi05-native")
        self.assertTrue(row["success"])
        self.assertEqual((row["vla_calls"], row["gate_calls"]), (3, 0))
        self.assertEqual([e["step"] for e in row["events"] if "new_prediction" in e], [0, 50, 100])
        self.assertEqual(FakeWorker.executed, [[float(i)] * 14 for i in [*range(50), *range(50), *range(10)]])
        self.assertEqual(row["solver_steps_per_call"], [10] * 3)

    def test_forced_replan_budgets_share_timing_and_noise(self):
        high = self.run_mode("replan40-k10")
        low = self.run_mode("replan40-k5")
        self.assertEqual([e["step"] for e in high["events"] if "new_prediction" in e], [0, 40, 80])
        self.assertEqual([e["new_prediction"]["sampling_seed"] for e in high["events"] if "new_prediction" in e],
                         [e["new_prediction"]["sampling_seed"] for e in low["events"] if "new_prediction" in e])
        self.assertEqual(low["solver_steps_per_call"], [5] * 3)

    def test_queue_exhaustion_does_not_advance_jev_check(self):
        row = self.run_mode("jev-check40-k10")
        self.assertEqual(row["jev_check_steps"], [0, 40, 80])
        self.assertEqual([e["step"] for e in row["events"] if "new_prediction" in e], [0, 50, 100])
        self.assertEqual(next(e["check_due"] for e in row["events"] if e["step"] == 50), 80)

    def test_frequent_checks_do_not_force_replan(self):
        row = self.run_mode("jev-check10-k10")
        self.assertEqual(row["jev_check_steps"], list(range(0, 110, 10)))
        self.assertEqual(row["vla_calls"], 3)

    def test_adaptive_interval_uses_jev_choice(self):
        FakeGate.interval = 10
        row = self.run_mode("jev-adaptive-check-k10")
        self.assertEqual(row["jev_check_steps"], list(range(0, 110, 10)))
        self.assertEqual(set(row["chosen_check_intervals"]), {10})
        self.assertEqual(set(row["solver_steps_per_call"]), {10})

    def test_budget_only_forces_replanning_and_ignores_continue(self):
        row = self.run_mode("jev-budget-check40")
        self.assertEqual(row["jev_check_steps"], [0, 40, 80])
        self.assertEqual([e["step"] for e in row["events"] if "new_prediction" in e], [0, 40, 80])
        self.assertEqual(row["solver_steps_per_call"], [5, 5, 5])

    def test_joint_keeps_budget_at_unscheduled_queue_exhaustion(self):
        row = self.run_mode("jev-joint")
        self.assertEqual(row["jev_check_steps"], [0, 40, 80])
        self.assertEqual(row["solver_steps_per_call"], [5, 5, 5])

    def test_replan_does_not_rebase_fixed_clock(self):
        FakeGate.replan = True
        row = self.run_mode("jev-check40-k10")
        self.assertEqual([e["step"] for e in row["events"] if "new_prediction" in e], [0, 40, 80])

    def test_initial_fingerprint_mismatch_unscored(self):
        row = self.run_mode("jev-joint", expected="wrong")
        self.assertEqual(row["status"], "setup_error")
        self.assertIsNone(row["success"])
        self.assertEqual(row["gate_calls"], 0)

    def test_bad_budget_echo_is_error_not_policy_failure(self):
        FakeClient.bad_echo = True
        row = self.run_mode("pi05-native")
        self.assertEqual(row["status"], "runtime_error")
        self.assertEqual(row["steps"], 0)

    def test_gate_failure_is_explicit_without_silent_fallback(self):
        FakeGate.fail = True
        row = self.run_mode("jev-joint")
        self.assertEqual(row["status"], "runtime_error")
        self.assertEqual(len(row["gate_errors"]), 1)
        self.assertEqual(row["vla_calls"], 0)

    def test_warmup_not_counted_and_all_arms_warm_both_models(self):
        row = self.run_mode("pi05-native", warmup=True)
        self.assertEqual(len(FakeClient.requests), row["vla_calls"] + 4)
        self.assertEqual(len(FakeGate.states), 3)
        self.assertEqual(row["gate_calls"], 0)

    def test_gate_has_no_oracle_or_identifying_seed(self):
        self.run_mode("jev-joint")
        for state in FakeGate.states:
            self.assertTrue({"control_step", "queue_empty", "last_solver_steps", "action_horizon"} <= state.keys())
            self.assertFalse({"success", "seed", "case_id", "expert", "reward", "object_pose"} & state.keys())

    def test_full_mock_suite_contains_all_three_factor_contrasts(self):
        rows = [self.run_mode(m) for m in MODE_SPECS]
        report = runner.aggregate_reports([{"rows": rows, "complete": True}], ["test"], list(MODE_SPECS), 1)
        self.assertTrue(report["complete"])
        self.assertEqual(report["planned"], 8)
        self.assertEqual(len(report["mechanism_comparisons"]), 10)
        self.assertEqual(report["summary"]["replan40-k5"]["solver_steps_total"], 15)

    def test_case_checkpoint_is_single_immutable_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, destination = Path(tmp) / "output", Path(tmp) / "remote"
            output.mkdir()
            for mode in ("pi05-native", "jev-joint"):
                folder = output / ("test-2000--" + mode)
                folder.mkdir()
                (folder / "result.json").write_text('{}')
            for name in ("report.json", "case-preparation.json"):
                (output / name).write_text('{}')
            saved = runner.archive_case(output, {"id": "test-2000"}, ["pi05-native", "jev-joint"], destination)
            self.assertEqual(len(list(destination.iterdir())), 1)
            self.assertEqual(len(saved["sha256"]), 64)
            self.assertFalse((output / "test-2000.tar.gz").exists())
            with self.assertRaises(ValueError):
                runner.archive_case(output, {"id": "test-2000"}, ["pi05-native", "jev-joint"], destination)


if __name__ == "__main__":
    unittest.main()
