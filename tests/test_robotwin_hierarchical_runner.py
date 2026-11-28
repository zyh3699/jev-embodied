import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from embodied_jev import robotwin_hierarchical_compare as runner
from embodied_jev.robotwin_hierarchical import MODE_SPECS, STAGE_OPTIONS, noise_seed
from embodied_jev.robotwin_protocol import CAMERAS, encode_image

CALLS = []


def observation(step=0):
    packet = encode_image(np.zeros((4, 4, 3), dtype=np.uint8))
    return {"prompt": "Move the object", "state": [float(step)] * 14,
            "images": {key: packet for key in CAMERAS}}


class FakeWorker:
    terminal_step = 110
    executed = []
    captures = []
    def __init__(self):
        self.step = 0
    def request(self, value, **kwargs):
        if value["command"] == "reset":
            return {"observation": observation(), "robot_info": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
                    "dimension": 14, "step_limit": 200, "success": False}
        self.step += 1
        self.executed.append(value["action"])
        self.captures.append((self.step, value["capture"]))
        return {"observation": observation(self.step), "terminal": self.step == self.terminal_step,
                "success": self.step == self.terminal_step}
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
        CALLS.append(("VLA", int(json["state"][0])))
        base = json["state"][0] * 100 + json["num_steps"] / 1000
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            "actions": [[base + i] * 14 for i in range(50)],
            "num_steps": 99 if self.bad_echo else json["num_steps"], "model_seconds": .1})
    def close(self):
        pass


class FakeGate:
    seen = []
    choices = {"I": "continue", "B": "steps_5", "S": "check_40"}
    fail = False
    def __init__(self, *args, **kwargs):
        pass
    def health(self):
        return {"ready": True}
    def choose_stage(self, stage, state, image):
        CALLS.append((stage, state["control_step"]))
        self.seen.append((stage, state.copy()))
        if self.fail:
            raise ValueError("bad model response")
        return {"stage": stage, "probabilities": {
            key: float(key == self.choices[stage]) for key in STAGE_OPTIONS[stage]}}
    def choose_flat(self, state, image):
        CALLS.append(("flat", state["control_step"]))
        return {"distributions": {"replan": {"continue": .9, "replan": .1},
                "interval": {"check_10": .1, "check_40": .9},
                "compute": {"steps_5": .9, "steps_10": .1},
                "evidence": {"sufficient": .9, "uncertain": .1}}}
    def close(self):
        pass


class HierarchicalRunnerTests(unittest.TestCase):
    def setUp(self):
        CALLS.clear()
        FakeClient.requests, FakeWorker.executed, FakeWorker.captures, FakeGate.seen = [], [], [], []
        FakeClient.bad_echo = FakeGate.fail = False
        FakeGate.choices = {"I": "continue", "B": "steps_5", "S": "check_40"}
        FakeWorker.terminal_step = 110

    def run_mode(self, mode="jev-hier-full", expected=None, warmup=False):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(pi05_url="local", gate_url="local", worker_python="fake", warmup=warmup,
                                   max_steps=0, episode_timeout=100, continue_threshold=.55, evidence_threshold=.65)
            directory = Path(tmp) / "episode"
            with patch.object(runner, "worker", side_effect=lambda *a: FakeWorker()), \
                    patch.object(runner.httpx, "Client", FakeClient), \
                    patch.object(runner, "HierarchicalGateClient", FakeGate), patch.object(runner, "save_media"):
                row = runner.episode(args, {"id": "test-3000", "task": "test", "seed": 3000}, mode, directory, expected)
            self.saved = json.loads((directory / "result.json").read_text())
            self.images = sorted(p.name for p in (directory / "decision-inputs").glob("*.png"))
            return row

    def test_initial_empty_skips_I_but_executes_B_actual_VLA_then_S(self):
        row = self.run_mode()
        self.assertTrue(row["success"], row.get("error"))
        self.assertEqual([stage for stage, step in CALLS if step == 0], ["B", "VLA", "S"])
        self.assertEqual(row["events"][0]["intervention_source"], "queue_exhaustion")

    def test_replan_order_and_S_receives_actual_new_queue(self):
        FakeGate.choices["I"] = "replan"
        row = self.run_mode()
        self.assertTrue(row["success"], row.get("error"))
        self.assertEqual([s for s, t in CALLS if t == 40], ["I", "B", "VLA", "S"])
        event = next(e for e in row["events"] if e["step"] == 40)
        state = next(s["input"] for s in event["stages"] if s["stage"] == "S")
        self.assertEqual(state["queue_source"], "new_prediction")
        self.assertTrue(state["selected_replan"])
        self.assertEqual(state["prediction_age_steps"], 0)
        self.assertEqual(state["next_actions"][0][0], float(format(event["new_prediction"]["actions"][0][0], ".4g")))

    def test_continue_skips_B_and_S_receives_old_queue(self):
        row = self.run_mode()
        self.assertEqual([s for s, t in CALLS if t == 40], ["I", "S"])
        state = next(state for stage, state in FakeGate.seen if stage == "S" and state["control_step"] == 40)
        self.assertEqual(state["queue_source"], "existing_prediction")
        self.assertFalse(state["selected_replan"])
        self.assertEqual(state["prediction_age_steps"], 40)
        self.assertEqual(state["remaining_steps"], 10)

    def test_schedule_crosses_queue_expiration_without_rebasing_pending_check(self):
        row = self.run_mode()
        self.assertEqual(row["jev_check_steps"], [0, 40, 80])
        self.assertEqual([s for s, t in CALLS if t == 50], ["B", "VLA"])
        event = next(e for e in row["events"] if e["step"] == 50)
        self.assertTrue(event["schedule_preserved"])
        self.assertEqual(event["next_check_due"], 80)
        self.assertEqual(row["solver_steps_per_call"], [5, 5, 5])

    def test_I_abstention_preserves_queue_and_forces_check10_without_S_override(self):
        FakeGate.choices["I"] = "uncertain"
        row = self.run_mode()
        event = next(e for e in row["events"] if e["step"] == 40)
        self.assertFalse(event["replan"])
        self.assertEqual(event["next_check_due"], 50)
        self.assertEqual([s for s, t in CALLS if t == 40], ["I"])
        self.assertEqual(row["fallback_counts"]["I"], 2)
        self.assertEqual(event["stages"][0]["selection_source"], "fixed_fallback")

    def test_B_and_S_abstentions_are_not_model_selected_defaults(self):
        FakeGate.choices.update(B="uncertain", S="uncertain")
        row = self.run_mode()
        self.assertEqual(set(row["solver_steps_per_call"]), {10})
        self.assertEqual(set(row["chosen_check_intervals"]), {10})
        for item in row["events"][0]["stages"]:
            self.assertEqual(item["model_choice"], "uncertain")
            self.assertTrue(item["fallback"])

    def test_new_twenty_step_schedule_uses_grid(self):
        FakeGate.choices["S"] = "check_20"
        row = self.run_mode()
        self.assertEqual(row["jev_check_steps"], [0, 20, 40, 60, 80, 100])
        self.assertTrue(all(step % 10 == 0 for step, capture in FakeWorker.captures if capture))

    def test_native_preserves_fifty_actions_and_no_scored_gate_calls(self):
        row = self.run_mode("pi05-native")
        self.assertEqual([e["step"] for e in row["events"] if "new_prediction" in e], [0, 50, 100])
        expected = [a for e in row["events"] for a in e["executed_prefix"]["actions"]]
        self.assertEqual(FakeWorker.executed, expected)
        self.assertEqual(row["gate_calls"], 0)
        self.assertEqual(row["solver_steps_per_call"], [10, 10, 10])

    def test_fixed_ten_and_forty_modes(self):
        for mode, interval in (("replan10-k10", 10), ("replan40-k10", 40)):
            row = self.run_mode(mode)
            self.assertEqual([e["step"] for e in row["events"] if "new_prediction" in e], list(range(0, 110, interval)))
            self.assertEqual(row["gate_calls"], 0)

    def test_ablation_masks_budget_and_schedule(self):
        row = self.run_mode("jev-hier-replan")
        self.assertEqual(row["stage_calls"]["B"], 0)
        self.assertEqual(row["stage_calls"]["S"], 0)
        self.assertEqual(set(row["solver_steps_per_call"]), {10})
        row = self.run_mode("jev-hier-replan-schedule")
        self.assertEqual(row["stage_calls"]["B"], 0)
        self.assertGreater(row["stage_calls"]["S"], 0)

    def test_flat_keeps_old_parallel_endpoint_and_binary_options(self):
        row = self.run_mode("jev-flat")
        self.assertEqual([s for s, t in CALLS if s != "VLA"], ["flat"] * 3)
        self.assertEqual(set(row["solver_steps_per_call"]), {5})
        self.assertIn("legacy parallel", row["events"][0]["stages"][0]["conditioning"])

    def test_paired_solver_budgets_share_seed_at_same_control_time(self):
        self.run_mode()
        low = {int(r["state"][0]): r["sampling_seed"] for r in FakeClient.requests}
        FakeGate.choices["B"] = "steps_10"
        FakeClient.requests = []
        self.run_mode()
        high = {int(r["state"][0]): r["sampling_seed"] for r in FakeClient.requests}
        self.assertEqual(low, high)
        self.assertEqual(low[50], noise_seed("test-3000", 50))

    def test_model_errors_do_not_silently_become_abstention(self):
        FakeGate.fail = True
        row = self.run_mode()
        self.assertEqual(row["status"], "runtime_error")
        self.assertEqual(row["vla_calls"], 0)
        self.assertTrue(row["gate_errors"])
        self.assertEqual(sum(row["fallback_counts"].values()), 0)

    def test_bad_vla_budget_echo_is_error(self):
        FakeClient.bad_echo = True
        self.assertEqual(self.run_mode()["status"], "runtime_error")

    def test_initial_mismatch_is_unscored(self):
        row = self.run_mode(expected="wrong")
        self.assertEqual(row["status"], "setup_error")
        self.assertIsNone(row["success"])

    def test_exact_stage_inputs_archived_and_no_evaluation_leaks(self):
        row = self.run_mode()
        self.assertEqual(self.saved["events"], row["events"])
        self.assertTrue(self.images)
        for stage, state in FakeGate.seen:
            self.assertFalse({"success", "seed", "case_id", "expert", "reward", "object_pose", "future"} & state.keys())
        for event in row["events"]:
            for item in event["stages"]:
                self.assertEqual(len(item["image_sha256"]), 64)
                self.assertIn("latency_seconds", item)

    def test_all_modes_share_identical_unscored_warmup(self):
        for mode in ("pi05-native", "jev-hier-full"):
            CALLS.clear()
            FakeClient.requests = []
            row = self.run_mode(mode, warmup=True)
            self.assertEqual(len(FakeClient.requests), row["vla_calls"] + 4)
            self.assertEqual([s for s, t in CALLS[:8]], ["VLA"] * 4 + ["I", "B", "S", "flat"])

    def test_mock_all_modes_aggregate_without_claiming_training(self):
        rows = [self.run_mode(mode) for mode in MODE_SPECS]
        report = runner.aggregate_reports([{"rows": rows, "complete": True}], ["test"], list(MODE_SPECS), 1)
        self.assertTrue(report["complete"])
        self.assertEqual(report["planned"], 8)
        self.assertIn("No fine-tuning", report["current_training"])
        self.assertIn("not compute matched", report["random_policy"])


if __name__ == "__main__":
    unittest.main()
