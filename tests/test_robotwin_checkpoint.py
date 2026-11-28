import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from embodied_jev.robotwin_checkpoint import (CHECKPOINT_MODE, REFERENCE_MODE, SCHEMA,
                                              compare_with_reference, file_sha256, load_reference_cases)
from embodied_jev.robotwin_scale import merge_reports

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("checkpoint_scale_launcher", ROOT / "scripts/dlc_robotwin_scale.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def scene(seed=1000):
    return {"id": f"open_microwave-{seed}", "task": "open_microwave", "seed": seed,
            "prompt": "Open the microwave", "task_config": "demo_clean",
            "expected_initial_fingerprint": "a" * 64, "checkpoint_steps": [10, 110],
            "reference_steps": 200, "native_step_limit": 1500}


class CheckpointTests(unittest.TestCase):
    def load(self, cases, count=1, **overrides):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps({"schema": SCHEMA, "reference_mode": REFERENCE_MODE,
                                        "task_config": "demo_clean", "cases": cases, **overrides}))
            return load_reference_cases(path, file_sha256(path), ["open_microwave"], count)

    def test_frozen_selection_is_deterministic_and_keeps_exact_checkpoints(self):
        result = self.load([scene(1001), scene(1000)])
        self.assertEqual(result[0]["seed"], 1000)
        self.assertEqual(result[0]["checkpoint_steps"], [10, 110])

    def test_reference_outcomes_and_future_evidence_are_not_loaded_into_cases(self):
        item = {**scene(), "success": True, "object_pose": [1, 2, 3], "reference_actions": [[7] * 14]}
        selected = self.load([item])[0]
        for key in ("success", "object_pose", "reference_actions"):
            self.assertNotIn(key, selected)

    def test_reference_manifest_hash_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text("{}")
            for digest in (None, "0" * 64):
                with self.assertRaisesRegex(ValueError, "hash"):
                    load_reference_cases(path, digest, [], 1)

    def test_bad_or_duplicate_schedules_are_rejected(self):
        for steps in ([10, 10], [110, 10], [0], [11], [True], [200]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                self.load([{**scene(), "checkpoint_steps": steps}])
        with self.assertRaises(ValueError):
            self.load([scene(), scene()])

    def test_short_reference_rollout_may_have_no_checkpoints(self):
        item = {**scene(), "reference_steps": 8, "checkpoint_steps": []}
        self.assertEqual(self.load([item])[0]["checkpoint_steps"], [])

    def test_reference_config_or_case_count_mismatch_is_not_silently_resampled(self):
        with self.assertRaises(ValueError):
            self.load([scene()], task_config="demo_randomized")
        with self.assertRaises(ValueError):
            self.load([scene()], count=2)

    def test_single_supplement_route_aggregation_needs_no_native_rows(self):
        case = scene()
        row = {"id": case["id"], "case": case, "mode": CHECKPOINT_MODE, "success": True,
               "status": "success", "initial_fingerprint": "a" * 64, "gate_errors": [],
               "vla_calls": 3, "gate_calls": 0, "rollout_seconds": 5}
        report = merge_reports([{"complete": True, "rows": [row]}], [case["task"]], [CHECKPOINT_MODE], 1)
        self.assertTrue(report["complete"])
        self.assertEqual(report["paired_vs_native"], {})
        old = copy.deepcopy(row)
        old.update(mode=REFERENCE_MODE, success=False, status="native_step_budget")
        comparison = compare_with_reference({"modes": [REFERENCE_MODE], "rows": [old]}, report)
        self.assertEqual(comparison["paired_vs_reference"][REFERENCE_MODE]["gains"], [case["id"]])
        old["initial_fingerprint"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            compare_with_reference({"modes": [REFERENCE_MODE], "rows": [old]}, report)

    def test_supplement_plan_only_runs_500_new_episodes(self):
        protocol = json.loads((ROOT / "benchmarks/robotwin2-full50.json").read_text())
        protocol["modes"] = [CHECKPOINT_MODE]
        config = {"full_protocol": protocol, "checkpoint_reference": {
            "manifest": "reference/checkpoints.json", "manifest_sha256": "a" * 64}}
        plan = launcher.plan(config, "full-clean", 1)
        self.assertEqual(plan["planned_episodes"], 500)
        self.assertEqual(plan["settings"]["cases_manifest"], "reference/checkpoints.json")
        self.assertEqual(launcher.plan(config, "smoke", 1)["planned_episodes"], 1)
        self.assertEqual(launcher.plan(config, "smoke", 1)["settings"]["seed_start"], 1000)
        with self.assertRaisesRegex(ValueError, "randomized"):
            launcher.plan(config, "full-randomized", 1)


if __name__ == "__main__":
    unittest.main()
