from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embodied_jev import robotwin_counterfactual_compare as runner
from test_robotwin_counterfactual import observation, audit
from test_robotwin_counterfactual import label_record


class FakeWorker:
    instances = []
    corrupt = False
    terminal_step = 75
    def __init__(self):
        self.steps, self.actions = 0, []
        self.instances.append(self)
    def request(self, message, **kwargs):
        if message["command"] == "reset":
            self.steps = 0
            return {"observation": observation(), "robot_info": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
                    "dimension": 14, "step_limit": 100, "success": False, "terminal": False}
        if message["command"] == "audit_state":
            value = audit(self.steps)
            if self.corrupt and len(self.instances) > 1 and self.steps:
                value["actors"]["object#0"]["linear_velocity"][0] = 1.
            return {"audit_state": value}
        self.actions.append(deepcopy(message["action"])); self.steps += 1
        return {"observation": observation(self.steps), "success": self.steps == self.terminal_step,
                "terminal": self.steps == self.terminal_step}
    def close(self):
        pass


class FakeClient:
    requests = []
    def post(self, path, *, json):
        self.requests.append(deepcopy(json))
        value = {"actions": [[i+0.123456789012345] * 14 for i in range(50)], "num_steps": json["num_steps"]}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: value)
    def close(self):
        pass


def args(**changes):
    return SimpleNamespace(**{**dict(worker_python="fake", pi05_url="local", max_steps=0, episode_timeout=100,
        anchors_per_scene=1, anchor_stride=50, replicates=2, warmup=False, save_media=False,
        phase="intervention_budget", continue_runtime_errors=True, checkpoint_root=None,
        tasks=["move"], seeds_per_task=1), **changes})


class CounterfactualRunnerTests(unittest.TestCase):
    def setUp(self):
        FakeWorker.instances, FakeClient.requests = [], []
        FakeWorker.corrupt, FakeWorker.terminal_step = False, 75

    def patches(self):
        return patch.multiple(runner, worker=lambda *a: FakeWorker(), client_for=lambda *a: FakeClient())

    def make_donor(self, root, arguments=None):
        return runner.donor(arguments or args(), {"id": "move-3000", "task": "move", "seed": 3000, "prompt": "Move object"}, root/"donor")

    def test_donor_preserves_full_precision_and_anchor_queue(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            d = self.make_donor(Path(tmp))
            self.assertEqual(d["status"], "complete")
            a = d["anchors"][0]
            self.assertEqual((a["step"], a["cursor"], len(a["queue"])), (10, 10, 50))
            self.assertEqual(a["prefix_actions"], d["executed_actions"][:10])
            self.assertEqual(a["prefix_actions"][0][0], .123456789012345)
            self.assertEqual(a["snapshot"]["observation"], observation(10))

    def test_configured_start_selects_t40_without_future_outcome_selection(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            d = self.make_donor(Path(tmp), args(anchor_start_step=40))
            self.assertEqual(d["anchors"][0]["step"], 40)
            self.assertEqual(d["anchors"][0]["cursor"], 40)
            self.assertEqual(d["anchor_selection"]["start_step"], 40)
            self.assertEqual(d["anchors"][0]["prefix_actions"], d["executed_actions"][:40])

    def test_invalid_anchor_start_rejected_in_plan(self):
        for start in (0, 15, -10):
            with self.subTest(start=start), self.assertRaises(SystemExit):
                runner.main(["--plan", "--tasks", "move", "--anchor-start-step", str(start)])

    def test_branch_replays_only_saved_actions_and_common_tail(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            root = Path(tmp); a = self.make_donor(root)["anchors"][0]
            FakeClient.requests = []
            row = runner.run_branch(args(), a, "C", 0, root/"C")
            self.assertTrue(row["valid"])
            self.assertEqual(FakeWorker.instances[-1].actions[:10], a["prefix_actions"])
            self.assertEqual([round(x["state"][0]*100) for x in FakeClient.requests], [20, 60])
            self.assertEqual([e["step"] for e in row["events"]], [20, 60])
            self.assertTrue(all("audit_state" not in x for x in FakeClient.requests))

    def test_budget_branches_share_noise_and_tail_not_prefix_vla(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            root = Path(tmp); a = self.make_donor(root)["anchors"][0]
            low = runner.run_branch(args(), a, "R5", 0, root/"low")
            high = runner.run_branch(args(), a, "R10", 0, root/"high")
            self.assertEqual(low["sampling_seeds"], high["sampling_seeds"])
            self.assertEqual(low["solver_steps_per_call"], [5, 10, 10])
            self.assertEqual(high["solver_steps_per_call"], [10, 10, 10])
            self.assertEqual([e["step"] for e in high["events"]], [10, 20, 60])

    def test_physics_mismatch_is_retained_invalid_and_never_queries_vla(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            root = Path(tmp); a = self.make_donor(root)["anchors"][0]
            FakeWorker.corrupt = True; FakeClient.requests = []
            row = runner.run_branch(args(), a, "R10", 0, root/"bad")
            self.assertFalse(row["valid"]); self.assertIsNone(row["success"])
            self.assertEqual(row["status"], "invalid_anchor_replay")
            self.assertEqual(FakeClient.requests, [])
            self.assertTrue((root/"bad"/"result.json").exists())

    def test_truncated_debug_rollout_does_not_create_failure_label(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            root = Path(tmp); a = self.make_donor(root)["anchors"][0]; a["max_steps"] = 30
            row = runner.run_branch(args(), a, "R10", 0, root/"short")
            self.assertFalse(row["valid"]); self.assertIsNone(row["success"])
            self.assertEqual(row["status"], "truncated_debug_budget")

    def test_collect_and_aggregate_preserve_all_six_raw_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            a = args(output=Path(tmp)/"run")
            case = {"id": "move-3000", "task": "move", "seed": 3000, "prompt": "Move object"}
            def prepare(arguments, output):
                runner.write(output/"case-preparation.json", {"cases": [case]}); return [case]
            with patch.object(runner, "prepare_cases", side_effect=prepare):
                result = runner.collect(a)
            self.assertTrue(result["complete"])
            self.assertEqual((result["planned"], result["recorded"]), (6, 6))
            labels = json.loads((a.output/"labels.json").read_text())
            self.assertEqual(len(labels["samples"][0]["outcomes"]), 6)
            self.assertEqual(labels["summary"]["interval_labels"], 0)
            with self.assertRaises(ValueError):
                runner.aggregate_reports([result, result], ["move"], 1, 1, 2)

    def test_plan_does_not_import_httpx(self):
        code = "import runpy,sys;sys.argv=['x','--plan','--tasks','move'];runpy.run_module('embodied_jev.robotwin_counterfactual_compare',run_name='__main__');assert 'httpx' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["maximum_branch_executions"], 6)

    def test_interval_bootstrap_refuses_untrained_reference(self):
        with self.assertRaises(ValueError):
            runner.collect(args(phase="interval-bootstrap"))

    def test_exporter_preserves_raw_outcomes_and_source_locator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); record = label_record()
            record["input_ref"] = {"path": "scene/anchor.json", "field": "public_input"}
            source, target = root/"report.json", root/"labels.json"
            source.write_text(json.dumps({"anchors": [record]}))
            script = Path(__file__).resolve().parents[1]/"scripts"/"export_counterfactual_labels.py"
            result = subprocess.run([sys.executable, str(script), str(source), "--output", str(target)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            value = json.loads(target.read_text())["samples"][0]
            self.assertEqual(value["input_ref"]["source_report"], str(source.resolve()))
            self.assertEqual(len(value["outcomes"]), 6)
            self.assertIsNone(value["targets"]["interval"]["target"])

    def test_preparation_failure_still_saves_planned_denominator(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            a = args(output=Path(tmp)/"run")
            with patch.object(runner, "prepare_cases", side_effect=RuntimeError("no eligible scene")):
                with self.assertRaises(RuntimeError): runner.collect(a)
            report = json.loads((a.output/"report.json").read_text())
            self.assertEqual(report["planned"], 6)
            self.assertEqual(report["summary"]["unrecorded_branches"], 6)
            self.assertFalse(report["complete"])
            self.assertIn("preparation_error", report)

    def test_aggregate_invalid_rows_are_not_counted_as_task_failures(self):
        record = label_record(); record["branches"][0].update(valid=False, success=None, status="invalid_anchor_replay")
        donor = {"id": record["case"]["id"], "case": record["case"], "status": "complete"}
        report = runner.aggregate_reports([{"donors": [donor], "anchors": [record], "rows": record["branches"]}], ["move"], 1, 1, 2)
        self.assertTrue(report["collection_complete"])
        self.assertFalse(report["complete"])
        self.assertEqual(report["summary"]["invalid_counts"], {"invalid_anchor_replay": 1})

    def test_early_donor_termination_records_all_missing_anchor_branches(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            FakeWorker.terminal_step = 5
            a = args(output=Path(tmp)/"run")
            case = {"id": "move-3000", "task": "move", "seed": 3000, "prompt": "Move object"}
            def prepare(arguments, output):
                runner.write(output/"case-preparation.json", {"cases": [case]}); return [case]
            with patch.object(runner, "prepare_cases", side_effect=prepare): report = runner.collect(a)
            self.assertEqual((report["recorded"], report["planned"]), (6,6))
            self.assertFalse(report["complete"])
            self.assertEqual(report["summary"]["invalid_counts"], {"missing_donor_anchor": 6})


if __name__ == "__main__":
    unittest.main()
