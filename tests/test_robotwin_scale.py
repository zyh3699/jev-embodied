import copy
import importlib.util
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from embodied_jev.robotwin_device import pci_identity
from embodied_jev.robotwin_scale import (FULL_MODES, compact_row, merge_reports, random_replan,
                                        read_official_step_limits, shard_tasks)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("scale_launcher", ROOT / "scripts/dlc_robotwin_scale.py")
launcher = importlib.util.module_from_spec(spec)
import sys
sys.path.insert(0, str(ROOT / "scripts"))
spec.loader.exec_module(launcher)


def row(task, seed, mode, success=True):
    return {"id": f"{task}-{seed}", "case": {"task": task, "seed": seed}, "mode": mode,
            "success": success, "status": "success" if success else "native_step_budget", "steps": 30,
            "initial_fingerprint": f"{task}-{seed}", "gate_errors": [], "rollout_seconds": 3.,
            "vla_calls": 1, "gate_calls": int("decider" in mode), "events": [{"new_prediction": [[1] * 14] * 50}]}


class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT / "benchmarks/robotwin2-full50.json").read_text())
        self.tasks = sorted(self.protocol["official_step_limits"])

    def test_catalogue_contains_all_fifty_unique_tasks(self):
        self.assertEqual(len(self.tasks), 50)
        self.assertEqual(self.protocol["seeds_per_task"], 10)
        self.assertEqual(self.protocol["random_replan_probability"], 41 / 145)

    def test_gpu_shards_cover_all_tasks_without_overlap(self):
        for count in (1, 2, 4, 8):
            shards = shard_tasks(self.tasks, count, self.protocol["official_step_limits"])
            self.assertEqual(sorted(t for shard in shards for t in shard), self.tasks)
            self.assertTrue(all(shards))
            self.assertEqual(shards, shard_tasks(self.tasks, count, self.protocol["official_step_limits"]))

    def test_invalid_gpu_partition_is_rejected(self):
        for count in (0, 51, -1):
            with self.assertRaises(ValueError):
                shard_tasks(self.tasks, count)

    def test_random_control_is_case_seeded_and_does_not_change_global_rng(self):
        random.seed(123)
        state = random.getstate()
        first = [random_replan("case", i) for i in range(100)]
        self.assertEqual(first, [random_replan("case", i) for i in range(100)])
        self.assertEqual(state, random.getstate())
        self.assertTrue(any(first) and not all(first))

    def test_random_probability_limits(self):
        self.assertFalse(random_replan("case", 0, 0))
        self.assertTrue(random_replan("case", 0, 1))
        with self.assertRaises(ValueError):
            random_replan("case", -1)

    def test_pci_identity_normalizes_driver_and_sapien_forms(self):
        self.assertEqual(pci_identity("00000000:A0:00.0"), pci_identity("pci:0000:a0:00.0"))
        with self.assertRaises(ValueError):
            pci_identity("bad")

    def test_report_compaction_retains_audit_reference(self):
        original = row("a", 1000, "pi05-native")
        result = compact_row(original)
        self.assertNotIn("events", result)
        self.assertEqual(result["event_count"], 1)
        self.assertIn("events", original)

    def test_merge_is_complete_only_for_all_requested_scenes_and_routes(self):
        rows = [row(t, 1000, m) for t in ("a", "b") for m in FULL_MODES]
        merged = merge_reports([{"complete": True, "rows": rows[:3]}, {"complete": True, "rows": rows[3:]}],
                               ["a", "b"], seeds_per_task=1)
        self.assertTrue(merged["complete"])
        self.assertEqual(merged["planned"], 6)
        self.assertEqual(merged["summary"]["pi05-native"]["task_macro_success_rate"], 1.)
        partial = merge_reports([{"complete": True, "rows": rows[:3]}], ["a", "b"], seeds_per_task=1)
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["planned"], 6)

    def test_duplicate_lane_results_are_rejected(self):
        record = {"complete": True, "rows": [row("a", 1000, m) for m in FULL_MODES]}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            merge_reports([record, copy.deepcopy(record)], ["a"], seeds_per_task=1)

    def test_cross_route_fingerprint_mismatch_is_rejected(self):
        rows = [row("a", 1000, m) for m in FULL_MODES]
        rows[-1]["initial_fingerprint"] = "different"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            merge_reports([{"rows": rows}], ["a"], seeds_per_task=1)

    def test_gate_errors_make_completed_run_invalid(self):
        rows = [row("a", 1000, m) for m in FULL_MODES]
        rows[1]["gate_errors"] = ["timeout"]
        self.assertFalse(merge_reports([{"complete": True, "rows": rows}], ["a"], seeds_per_task=1)["complete"])

    def test_read_only_work_plan_and_official_step_budgets(self):
        value = launcher.plan({"full_protocol": self.protocol}, "full-clean", 4)
        self.assertEqual(value["planned_episodes"], 1500)
        self.assertEqual(value["settings"]["max_steps"], 0)
        self.assertEqual(value["settings"]["seed_start"], 1000)
        self.assertEqual(launcher.plan({"full_protocol": self.protocol}, "smoke", 4)["planned_episodes"], 12)

    def test_single_gpu_keeps_full_protocol_and_paired_scenes(self):
        single = launcher.plan({"full_protocol": self.protocol}, "full-clean", 1)
        parallel = launcher.plan({"full_protocol": self.protocol}, "full-clean", 4)
        self.assertEqual(single["settings"], parallel["settings"])
        self.assertEqual(single["gpu_lanes"], 1)
        self.assertEqual(single["shards"], [shard_tasks(self.tasks, 1, self.protocol["official_step_limits"])[0]])
        self.assertEqual(single["planned_episodes"], 1500)
        smoke = launcher.plan({"full_protocol": self.protocol}, "smoke", 1)
        self.assertEqual(smoke["planned_episodes"], 3)
        subset = launcher.plan({"full_protocol": self.protocol}, "full-clean", 1, ["open_microwave"])
        self.assertEqual(subset["planned_episodes"], 30)

    def test_cli_defaults_to_one_gpu_without_accessing_hardware_in_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "job.json"
            config.write_text(json.dumps({"full_protocol": self.protocol}))
            output = io.StringIO()
            with patch.object(sys, "argv", ["dlc_robotwin_scale.py", "--config", str(config), "--profile", "full-clean", "--plan"]), \
                    patch.object(launcher, "visible_devices", side_effect=AssertionError("Plan must not access GPUs")), \
                    patch.object(launcher, "prepare_runtime", side_effect=AssertionError("Plan must not restore files")), \
                    redirect_stdout(output):
                launcher.main()
            value = json.loads(output.getvalue())
            self.assertEqual(value["gpu_lanes"], 1)
            self.assertEqual(value["planned_episodes"], 1500)

    def test_official_flat_yaml_catalogue_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.yml"
            path.write_text("# official\na: 400\nb: 800\n")
            self.assertEqual(read_official_step_limits(path), {"a": 400, "b": 800})
            path.write_text("a: 400\na: 800\n")
            with self.assertRaises(ValueError):
                read_official_step_limits(path)


if __name__ == "__main__":
    unittest.main()
