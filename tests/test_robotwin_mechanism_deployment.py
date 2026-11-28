import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dlc_robotwin_mechanism as launcher
import package_robotwin_mechanism as packager
from embodied_jev.robotwin_scale import shard_tasks


def configuration():
    return {"mechanism_protocol": json.loads((ROOT / packager.MANIFEST).read_text()),
            "modes": packager.source_modes(), "evaluation_module": launcher.EVALUATION_MODULE}


def candidate(folder):
    """Small real archive fixture, without model/runtime copies or OSS access."""
    folder = Path(folder)
    config = configuration()
    config.update(project_archive=str(packager.RELEASE / "project.tar.gz"), output_root=packager.OUTPUT,
                  project_dir="/tmp/robotwin2-full50-project")
    for name in launcher.BOOTSTRAPS:
        shutil.copyfile(ROOT / "scripts" / name, folder / name)
    config["bootstrap_sha256"] = {name: launcher.checksum(folder / name) for name in launcher.BOOTSTRAPS}
    artifacts = {"mechanism_manifest": packager.MANIFEST, "selection_metadata": packager.SELECTION}
    config.update({key: {"path": name, "sha256": launcher.checksum(ROOT / name)} for key, name in artifacts.items()})
    with tarfile.open(folder / "project.tar.gz", "w:gz") as stream:
        for name in launcher.BOOTSTRAPS:
            stream.add(folder / name, arcname="robotwin2-full50-project/scripts/" + name)
        for name in artifacts.values():
            stream.add(ROOT / name, arcname="robotwin2-full50-project/" + name)
    config["project_sha256"] = launcher.checksum(folder / "project.tar.gz")
    (folder / "job.json").write_text(json.dumps(config))
    return config


class MechanismDeploymentTests(unittest.TestCase):
    def test_full_and_smoke_counts_and_fresh_seed_plan(self):
        full = launcher.plan(configuration(), "full", 4)
        smoke = launcher.plan(configuration(), "smoke", 4)
        self.assertEqual((full["planned_scenes"], full["planned_episodes"]), (40, 320))
        self.assertEqual((smoke["planned_scenes"], smoke["planned_episodes"]), (4, 32))
        self.assertEqual(full["settings"]["max_steps"], 0)
        self.assertEqual(smoke["settings"]["max_steps"], 60)
        self.assertEqual(full["settings"]["seed_start"], 2000)
        self.assertEqual(full["settings"]["seed_budget"], 100)
        self.assertTrue(all(len(tasks) == 1 for tasks in smoke["shards"]))
        for obsolete in ("sparse_interval", "random_replan_probability"):
            self.assertNotIn(obsolete, full["settings"])

    def test_plan_is_standalone_stdlib_and_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "bootstrap.py"
            shutil.copyfile(ROOT / "scripts/dlc_robotwin_mechanism.py", path)
            config_path = folder / "job.json"
            config_path.write_text(json.dumps(configuration()))
            before = sorted(p.name for p in folder.iterdir())
            result = subprocess.run([sys.executable, "-I", "-S", str(path), "--config", str(config_path),
                                     "--profile", "full", "--gpus", "4", "--plan"],
                                    check=True, capture_output=True, text=True, timeout=20)
            self.assertEqual(json.loads(result.stdout)["planned_episodes"], 320)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), before)

    def test_subset_is_explicit_and_sharding_matches_shared_helper(self):
        config = configuration()
        tasks = config["mechanism_protocol"]["tasks"][:2]
        value = launcher.plan(config, "full", 2, tasks)
        self.assertEqual(value["planned_episodes"], 80)
        self.assertEqual(value["requested_scope"], "explicit-task-subset")
        full = launcher.plan(config, "full", 4)
        self.assertEqual(full["shards"], shard_tasks(full["settings"]["tasks"], 4,
                                                   config["mechanism_protocol"]["official_step_limits"]))
        for selected, count in (([tasks[0], tasks[0]], 1), (["not_a_task"], 1), (tasks, 4)):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                launcher.plan(config, "full", count, selected)
        for count in (0, -1, 9, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                launcher.plan(config, "full", count)

    def test_old_seeds_and_non_eight_arm_jobs_are_rejected(self):
        config = configuration()
        config["mechanism_protocol"]["seed_start"] = 1000
        with self.assertRaises(ValueError):
            launcher.plan(config, "full", 4)
        config = configuration()
        config["modes"] = config["modes"][:-1]
        with self.assertRaises(ValueError):
            launcher.plan(config, "full", 4)

    def test_lane_configuration_and_uuid_mask(self):
        config = configuration()
        value = launcher.plan(config, "full", 4)
        device = {"uuid": "GPU-test-only", "pci_bus_id": "0000:09:00.0"}
        child = launcher.lane_config(config, value, 2, device, "/out/group", "/tmp/group")
        self.assertEqual(child["evaluation_module"], launcher.EVALUATION_MODULE)
        self.assertEqual(child["profiles"]["full"]["mechanism_checkpoint_root"], "/out/group/lane-02/checkpoints")
        self.assertEqual(child["mechanism_checkpoint_root"], "/out/group/lane-02/checkpoints")
        self.assertEqual(child["pi05_port"], 8133)
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "2,3"}):
            environment = launcher.lane_environment(device)
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "GPU-test-only")
        self.assertEqual(environment["ROBOTWIN_RENDER_DEVICE"], "cuda:0")
        self.assertEqual(environment["ROBOTWIN_EXPECTED_PCI_BUS_ID"], device["pci_bus_id"])

    def test_runtime_aggregation_uses_restored_python_not_bootstrap_dependencies(self):
        completed = subprocess.CompletedProcess([], 0, stdout='{"complete": true}', stderr="")
        with patch.object(launcher.subprocess, "run", return_value=completed) as run:
            self.assertTrue(launcher.aggregate_in_runtime("/tmp/project", [], ["task"], ["mode"], 5)["complete"])
        args, kwargs = run.call_args
        self.assertEqual(args[0][0], "/tmp/phase2-bootstrap/venvs/phase2/bin/python")
        self.assertIn("aggregate_reports", args[0][-1])
        self.assertEqual(kwargs["env"]["PYTHONPATH"], "/tmp/project/src")

    def test_preservation_errors_do_not_replace_original_exception(self):
        value = launcher.plan(configuration(), "full", 4)
        cause = RuntimeError("original lane launch failure")
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            with patch.object(launcher, "_write_json", side_effect=OSError("write denied")):
                state = launcher.finish_group(temporary, temporary, [], value, [1],
                    lambda *args: {"complete": False}, primary_error=cause)
        self.assertEqual(state["status"], "error")
        self.assertEqual(state["primary_error"], "RuntimeError: original lane launch failure")
        self.assertEqual(len(state["preservation_errors"]), 2)

    def test_aggregation_failure_still_retains_error_report_and_status(self):
        value = launcher.plan(configuration(), "full", 4)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            def broken(*args):
                raise ValueError("fingerprint mismatch")
            state = launcher.finish_group(temporary, temporary, [], value, [0] * 4, broken)
            report = json.loads((Path(temporary) / "report.json").read_text())
            saved = json.loads((Path(temporary) / "status.json").read_text())
        self.assertFalse(report["complete"])
        self.assertIn("fingerprint mismatch", report["aggregation_error"])
        self.assertEqual(state["status"], saved["status"])
        self.assertEqual(saved["status"], "error")

    def test_candidate_source_bootstrap_hashes_and_immutable_publish(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            candidate(folder)
            packager.verify_candidate(folder)
            launcher.verify_bootstraps(json.loads((folder / "job.json").read_text()), folder)
            existing = folder / "published"
            existing.mkdir()
            with patch.object(packager, "RELEASE", existing), patch.object(packager, "publish") as publish:
                config = json.loads((folder / "job.json").read_text())
                config["project_archive"] = str(existing / "project.tar.gz")
                (folder / "job.json").write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "immutable"):
                    packager.publish_candidate(folder)
                publish.assert_not_called()
            (folder / "dlc_robotwin.py").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "Bootstrap"):
                launcher.verify_bootstraps(config, folder)

    def test_prepare_is_local_four_objects_and_excludes_docs_media(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            folder = Path(temporary) / "candidate"
            config = packager.prepare(folder)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(packager.ARTIFACTS))
            self.assertEqual(config["modes"], packager.source_modes())
            self.assertEqual(launcher.plan(config, "full", 4)["planned_episodes"], 320)
            base = json.loads(packager.BASE_JOB.read_text())
            for key in packager.REUSED_KEYS:
                self.assertEqual(config[key], base[key])
            with tarfile.open(folder / "project.tar.gz") as stream:
                docs = [name for name in stream.getnames() if "/docs/" in name]
            self.assertEqual(set(docs), {"robotwin2-full50-project/" + packager.DOCUMENT,
                                         "robotwin2-full50-project/" + packager.SELECTION})
            with self.assertRaisesRegex(ValueError, "exists"):
                packager.prepare(folder)


if __name__ == "__main__":
    unittest.main()
