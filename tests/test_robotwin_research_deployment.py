"""CPU-only deployment contracts; no model, CUDA, OSS or remote access."""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dlc_robotwin as single
import dlc_robotwin_research as launcher
import package_robotwin_research as packager
from embodied_jev import robotwin_counterfactual_compare as collector
from embodied_jev import robotwin_hierarchical_compare as evaluator
from embodied_jev.robotwin_counterfactual import BRANCHES, REFERENCE_POLICY_VERSION
from embodied_jev.robotwin_hierarchical import MODE_SPECS
from embodied_jev.robotwin_scale import shard_tasks


def configuration():
    return {"research_protocol": json.loads((ROOT / packager.MANIFEST).read_text())}


def candidate(folder):
    """Minimal real release, sufficient for checksum verification without runtimes."""
    folder = Path(folder)
    config = configuration()
    config.update(project_archive=str(packager.RELEASE / "project.tar.gz"),
                  output_root=packager.OUTPUT, project_dir="/tmp/robotwin2-full50-project")
    for name in launcher.BOOTSTRAPS:
        shutil.copyfile(ROOT / "scripts" / name, folder / name)
    config["bootstrap_sha256"] = {name: launcher.checksum(folder / name) for name in launcher.BOOTSTRAPS}
    config["research_manifest"] = {"path": packager.MANIFEST,
                                   "sha256": launcher.checksum(ROOT / packager.MANIFEST)}
    with tarfile.open(folder / "project.tar.gz", "w:gz") as stream:
        for name in launcher.BOOTSTRAPS:
            stream.add(folder / name, arcname="robotwin2-full50-project/scripts/" + name)
        stream.add(ROOT / packager.MANIFEST, arcname="robotwin2-full50-project/" + packager.MANIFEST)
    config["project_sha256"] = launcher.checksum(folder / "project.tar.gz")
    (folder / "job.json").write_text(json.dumps(config))
    return config


def evaluation_cli(stage, profile="pilot", lane=0):
    config = configuration()
    value = launcher.plan(config, stage, profile, 4)
    device = {"uuid": "GPU-isolated", "pci_bus_id": "0000:09:00.0"}
    child = launcher.lane_config(config, value, lane, device, "/out/group", "/tmp/group")
    command = single.evaluation_command(child, profile, ROOT, Path("/tmp/out"),
                                        "/tmp/sim/bin/python", Path("/tmp/phase2-bootstrap"))
    return child, command


def parse_evaluator(command):
    """Use the real parser construction, stopping before filesystem or services."""
    class Parsed(Exception):
        pass
    captured = []
    original = argparse.ArgumentParser.parse_args
    def parse(parser, *args, **kwargs):
        captured.append(original(parser, command[3:]))
        raise Parsed
    with patch.object(argparse.ArgumentParser, "parse_args", new=parse):
        try:
            evaluator.main()
        except Parsed:
            pass
    if len(captured) != 1:
        raise AssertionError("Evaluation parser was not reached exactly once")
    return captured[0]


def collection_report(invalid=False):
    case = {"id": "hanging_mug-3000", "task": "hanging_mug", "seed": 3000,
            "task_config": "demo_clean", "prompt": "Hang the mug"}
    anchor = {"anchor_id": case["id"] + "--t10", "case": case, "step": 10,
              "phase": "intervention_budget", "replicates": 2, "valid": True,
              "matched_state_id": "same-audited-state", "reference_policy_version": REFERENCE_POLICY_VERSION,
              "input_ref": {"path": "anchor.json", "field": "public_input"}, "branches": []}
    for branch in BRANCHES:
        for replicate in range(2):
            bad = invalid and branch == "R5" and replicate == 1
            anchor["branches"].append({"anchor_id": anchor["anchor_id"], "case": case,
                "branch": branch, "replicate": replicate, "valid": not bad,
                "status": "invalid_anchor_replay" if bad else "success",
                "success": None if bad else True, "matched_state_id": anchor["matched_state_id"],
                "reference_policy_version": REFERENCE_POLICY_VERSION, "cost": {"wall_seconds": 1.}})
    return {"donors": [{"id": case["id"], "case": case, "status": "complete"}],
            "anchors": [anchor], "rows": copy.deepcopy(anchor["branches"])}


class ResearchDeploymentTests(unittest.TestCase):
    def test_pilot_is_eight_donors_then_forty_eight_branches_and_sixty_four_episodes(self):
        collect = launcher.plan(configuration(), "collect", "pilot", 4)
        evaluate = launcher.plan(configuration(), "evaluate", "pilot", 4)
        self.assertEqual((collect["planned_scenes"], collect["planned_donor_rollouts"],
                          collect["planned_episodes"]), (8, 8, 48))
        self.assertEqual((evaluate["planned_scenes"], evaluate["planned_donor_rollouts"],
                          evaluate["planned_episodes"]), (8, 0, 64))
        for value in (collect, evaluate):
            self.assertEqual(value["settings"]["max_steps"], 0)
            self.assertEqual(value["settings"]["seeds_per_task"], 2)
            self.assertEqual(len(value["shards"]), 4)
            self.assertTrue(all(len(s) == 1 for s in value["shards"]))
            if value["stage"] == "evaluate":
                self.assertIn("not trained-model", value["scope_note"])
            else:
                self.assertIn("interval labels masked", value["scope_note"])
        self.assertEqual(collect["settings"]["phase"], "intervention_budget")
        self.assertEqual(collect["settings"]["replicates"], 2)
        self.assertEqual(collect["settings"]["anchors_per_scene"], 1)
        self.assertEqual(evaluate["settings"]["modes"], list(MODE_SPECS))

    def test_full_and_evaluate_smoke_have_explicit_budgets(self):
        collect = launcher.plan(configuration(), "collect", "full", 4)
        evaluate = launcher.plan(configuration(), "evaluate", "full", 4)
        smoke = launcher.plan(configuration(), "evaluate", "smoke", 4)
        self.assertEqual((collect["planned_donor_rollouts"], collect["planned_episodes"]), (40, 240))
        self.assertEqual(evaluate["planned_episodes"], 320)
        self.assertEqual((smoke["planned_scenes"], smoke["planned_episodes"]), (4, 32))
        self.assertEqual(smoke["settings"]["max_steps"], 60)
        self.assertIn("not a success-rate", smoke["smoke_note"])

    def test_truncated_collection_smoke_is_rejected_not_mislabeled_valid(self):
        with self.assertRaisesRegex(ValueError, "smoke"):
            launcher.plan(configuration(), "collect", "smoke", 4)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "job.json"
            path.write_text(json.dumps(configuration()))
            argv = ["dlc_robotwin_research.py", "--config", str(path), "--stage", "all",
                    "--profile", "smoke", "--gpus", "4"]
            with patch.object(sys, "argv", argv), patch.object(launcher, "run", wraps=launcher.run) as run, \
                    patch.object(launcher, "verify_bootstraps") as verify, \
                    self.assertRaisesRegex(ValueError, "smoke"):
                launcher.main()
            run.assert_called_once()
            verify.assert_not_called()

    def test_seeds_are_disjoint_across_collection_evaluation_and_smoke(self):
        used = {}
        for stage, profile in (("collect", "pilot"), ("evaluate", "pilot"), ("evaluate", "smoke")):
            settings = launcher.plan(configuration(), stage, profile, 4)["settings"]
            start, budget = settings["seed_start"], settings["seed_budget"]
            used[stage, profile] = set(range(start, start + budget))
            self.assertGreaterEqual(start, 3000)
            self.assertFalse(used[stage, profile] & set(range(1000, 2100)))
        for a, a_seeds in used.items():
            for b, b_seeds in used.items():
                if a != b:
                    self.assertFalse(a_seeds & b_seeds, (a, b))
        for stage in ("collect", "evaluate"):
            self.assertEqual(launcher.plan(configuration(), stage, "pilot", 4)["settings"]["seed_start"],
                             launcher.plan(configuration(), stage, "full", 4)["settings"]["seed_start"])

    def test_effective_smoke_range_cannot_overlap_collection_or_old_scenes(self):
        config = configuration()
        config["research_protocol"]["collect_seed_start"] = 6000
        with self.assertRaises(ValueError):
            launcher.plan(config, "evaluate", "smoke", 4)
        config = configuration()
        config["research_protocol"]["smoke_seed_offset"] = -2000
        with self.assertRaises(ValueError):
            launcher.plan(config, "evaluate", "smoke", 4)

    def test_overlapping_historical_seeds_and_invalid_gpu_counts_are_rejected(self):
        for count in (0, -1, True, 5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                launcher.plan(configuration(), "evaluate", "pilot", count)
        for start in (1000, 2999, 3950):
            config = configuration()
            config["research_protocol"]["collect_seed_start"] = start
            with self.subTest(start=start), self.assertRaises(ValueError):
                launcher.plan(config, "collect", "pilot", 4)
        config = configuration()
        config["research_protocol"]["modes"] = list(MODE_SPECS)[:-1]
        with self.assertRaises(ValueError):
            launcher.plan(config, "evaluate", "pilot", 4)

    def test_stdlib_plan_without_source_runtime_gpu_or_filesystem_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for name in launcher.BOOTSTRAPS:
                shutil.copyfile(ROOT / "scripts" / name, folder / name)
            path = folder / "job.json"
            path.write_text(json.dumps(configuration()))
            for name in ("torch", "numpy", "httpx", "dlc_robotwin_scale"):
                (folder / (name + ".py")).write_text("raise RuntimeError('plan touched a forbidden dependency')\n")
            before = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
            env = {k: v for k, v in os.environ.items() if k not in
                   {"PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX"}}
            env["PYTHONPATH"] = ""
            result = subprocess.run([sys.executable, "-S", str(folder / "dlc_robotwin_research.py"),
                "--config", str(path), "--stage", "all", "--profile", "pilot", "--gpus", "4", "--plan"],
                cwd=folder, env=env, check=True, capture_output=True, text=True, timeout=20)
            plans = json.loads(result.stdout)
            self.assertEqual([p["stage"] for p in plans], ["collect", "evaluate"])
            self.assertEqual([p["planned_episodes"] for p in plans], [48, 64])
            after = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
            self.assertEqual(before, after, "--plan must not create bytecode or modify a release")

    def test_stage_all_order_and_stop_on_invalid_collection(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "job.json"
            path.write_text(json.dumps(configuration()))
            argv = ["dlc_robotwin_research.py", "--config", str(path), "--stage", "all",
                    "--profile", "pilot", "--gpus", "4"]
            with patch.object(sys, "argv", argv), patch.object(launcher, "run", side_effect=[0, 0]) as run:
                self.assertEqual(launcher.main(), 0)
            self.assertEqual([c.args[1:] for c in run.call_args_list],
                             [("collect", "pilot", 4), ("evaluate", "pilot", 4)])
            with patch.object(sys, "argv", argv), patch.object(launcher, "run", return_value=1) as run:
                self.assertEqual(launcher.main(), 1)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[1], "collect")

    def test_four_lane_uuid_masks_and_directories_remain_independent(self):
        config = configuration()
        value = launcher.plan(config, "evaluate", "pilot", 4)
        devices = [{"uuid": f"GPU-private-{i}", "pci_bus_id": f"0000:{9+i:02x}:00.0"} for i in range(4)]
        children = [launcher.lane_config(config, value, i, d, "/out/evaluate-pilot", "/tmp/research")
                    for i, d in enumerate(devices)]
        self.assertEqual(len({c["pi05_port"] for c in children}), 4)
        self.assertEqual(len({c["gate_port"] for c in children}), 4)
        self.assertEqual({c["evaluation_module"] for c in children}, {launcher.MODULES["evaluate"]})
        for i, (child, device) in enumerate(zip(children, devices)):
            settings = child["profiles"]["pilot"]
            self.assertEqual(settings["tasks"], value["shards"][i])
            self.assertEqual(child["result_id"], f"lane-{i:02d}")
            self.assertEqual(child["local_scratch_dir"], f"/tmp/research/lane-{i:02d}")
            self.assertEqual(settings["mechanism_checkpoint_root"], f"/out/evaluate-pilot/lane-{i:02d}/checkpoints")
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3,4,5"}):
                env = launcher.lane_environment(device)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], device["uuid"])
            self.assertEqual(env["ROBOTWIN_RENDER_DEVICE"], "cuda:0")
            self.assertEqual(env["ROBOTWIN_EXPECTED_PCI_BUS_ID"], device["pci_bus_id"])
        self.assertEqual(value["shards"], shard_tasks(value["settings"]["tasks"], 4,
                                      config["research_protocol"]["official_step_limits"]))

    def test_four_lane_run_restores_once_and_pins_disjoint_cpus_without_gpu_access(self):
        import dlc_robotwin_scale as scale
        import embodied_jev.robotwin_scale as source_scale
        config = configuration()
        config.update(output_root=packager.OUTPUT, project_sha256="source-pin",
                      research_manifest={"path": packager.MANIFEST, "sha256": "manifest-pin"})
        devices = [{"uuid": f"GPU-allocated-{i}", "pci_bus_id": f"0000:{9+i:02x}:00.0",
                    "compute_capability": [9, 0]} for i in range(5)]
        class Done:
            def poll(self):
                return 0
            def wait(self, **kwargs):
                return 0
        original_mkdir = Path.mkdir
        def local_only_mkdir(path, *args, **kwargs):
            if str(path).startswith(packager.OUTPUT + "/"):
                return None
            return original_mkdir(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                patch.object(launcher, "verify_bootstraps"), \
                patch.object(single, "prepare_runtime", return_value=ROOT) as restore, \
                patch.object(launcher, "heartbeat", return_value=nullcontext()), \
                patch.object(launcher.shutil, "disk_usage", return_value=SimpleNamespace(free=500 * 1024**3)), \
                patch.object(scale, "visible_devices", return_value=devices), \
                patch.object(source_scale, "read_official_step_limits", return_value=config["research_protocol"]["official_step_limits"]), \
                patch.object(launcher, "checksum", return_value="manifest-pin"), \
                patch.object(launcher.tempfile, "mkdtemp", return_value=temporary), \
                patch.object(Path, "mkdir", new=local_only_mkdir), \
                patch.object(launcher, "_write_json"), \
                patch.object(launcher.subprocess, "Popen", side_effect=lambda *a, **k: Done()) as popen, \
                patch.object(launcher.os, "sched_getaffinity", create=True, return_value=set(range(16))), \
                patch.object(launcher.os, "sched_setaffinity", create=True) as set_affinity, \
                patch.object(launcher.signal, "signal"), \
                patch.object(launcher.sys, "path", list(sys.path)), \
                patch.object(launcher, "finish_group", return_value={"status": "ok"}) as finish:
            self.assertEqual(launcher.run(config, "evaluate", "pilot", 4), 0)
            restore.assert_called_once()
            self.assertEqual(popen.call_count, 4)
            for index, call in enumerate(popen.call_args_list):
                command = call.args[0]
                self.assertIn("--prepared", command)
                self.assertEqual(command[1], str(ROOT / "scripts/dlc_robotwin.py"))
                self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], devices[index]["uuid"])
                self.assertTrue(call.kwargs["start_new_session"])
                call.kwargs["preexec_fn"]()
            self.assertEqual([c.args for c in set_affinity.call_args_list],
                             [(0, list(range(i, 16, 4))) for i in range(4)])
            self.assertEqual(finish.call_args.args[4], [0, 0, 0, 0])

    def test_both_stages_build_commands_accepted_by_actual_parsers(self):
        collect_config, collect_command = evaluation_cli("collect")
        collect_args = collector.parser().parse_args(collect_command[3:])
        evaluate_config, evaluate_command = evaluation_cli("evaluate")
        eval_args = parse_evaluator(evaluate_command)
        self.assertEqual(collect_command[2], launcher.MODULES["collect"])
        self.assertEqual(evaluate_command[2], launcher.MODULES["evaluate"])
        self.assertEqual(collect_args.seed_start, 3000)
        self.assertEqual(eval_args.seed_start, 4000)
        self.assertEqual(collect_args.replicates, 2)
        self.assertEqual(collect_args.anchor_start_step, 40)
        self.assertEqual(collect_args.phase, "intervention_budget")
        self.assertEqual(eval_args.modes, list(MODE_SPECS))
        self.assertTrue(collect_args.save_media)
        self.assertTrue(collect_args.warmup)
        self.assertTrue(eval_args.warmup)
        self.assertTrue(eval_args.require_gate_success)
        for args in (collect_args, eval_args):
            self.assertTrue(args.stable_case_order)
            self.assertTrue(args.compact_report)
            self.assertTrue(args.continue_runtime_errors)
            self.assertFalse(args.continue_preparation_errors)
        for obsolete in ("--sparse-interval", "--random-replan-probability"):
            self.assertNotIn(obsolete, collect_command)
            self.assertNotIn(obsolete, evaluate_command)
        self.assertNotIn("--gate-url", collect_command)
        self.assertNotIn("--modes", collect_command)
        self.assertNotIn("--require-gate-success", collect_command)
        self.assertEqual(str(collect_args.checkpoint_root), collect_config["mechanism_checkpoint_root"])
        self.assertEqual(str(eval_args.checkpoint_root), evaluate_config["mechanism_checkpoint_root"])

    def test_cross_lane_checkpoint_path_and_unlisted_entrypoint_are_rejected(self):
        child, _ = evaluation_cli("collect")
        child["profiles"]["pilot"]["mechanism_checkpoint_root"] = "/out/group/lane-01/checkpoints"
        with self.assertRaisesRegex(ValueError, "belong to this lane"):
            single.evaluation_command(child, "pilot", ROOT, Path("/tmp/out"), "sim", Path("/tmp/base"))
        child, _ = evaluation_cli("evaluate")
        child["evaluation_module"] = "unreviewed.runner"
        with self.assertRaisesRegex(ValueError, "Unknown evaluation"):
            single.evaluation_command(child, "pilot", ROOT, Path("/tmp/out"), "sim", Path("/tmp/base"))

    def test_runtime_aggregation_dispatches_to_each_actual_runner(self):
        result = subprocess.CompletedProcess([], 0, stdout='{"complete": true}', stderr="")
        for stage in ("collect", "evaluate"):
            settings = launcher.plan(configuration(), stage, "pilot", 4)["settings"]
            with patch.object(launcher.subprocess, "run", return_value=result) as run:
                self.assertTrue(launcher.aggregate_in_runtime(ROOT, stage, settings, []) ["complete"])
            command = run.call_args.args[0]
            kwargs = run.call_args.kwargs
            self.assertEqual(command[0], "/tmp/phase2-bootstrap/venvs/phase2/bin/python")
            self.assertIn(launcher.MODULES[stage], command[-1])
            payload = json.loads(kwargs["input"])
            self.assertEqual(payload[:2], [[], settings["tasks"]])
            if stage == "collect":
                self.assertEqual(payload[2:], [2, 1, 2])
            else:
                self.assertEqual(payload[2:], [list(MODE_SPECS), 2])
            self.assertEqual(kwargs["env"]["PYTHONPATH"], str(ROOT / "src"))

    def test_invalid_branch_keeps_denominator_raw_outcome_and_masked_interval(self):
        raw = collection_report(invalid=True)
        report = collector.aggregate_reports([raw], ["hanging_mug"], 1, 1, 2)
        self.assertTrue(report["collection_complete"])
        self.assertFalse(report["complete"])
        self.assertFalse(report["all_replays_valid"])
        self.assertEqual((report["planned"], report["recorded"]), (6, 6))
        self.assertEqual(report["summary"]["valid_branches"], 5)
        self.assertEqual(report["summary"]["invalid_counts"], {"invalid_anchor_replay": 1})
        self.assertEqual(len(report["rows"]), 6)
        self.assertIsNone(next(r for r in report["rows"] if not r["valid"])["success"])
        labels = collector.export_labels(raw["anchors"])
        self.assertEqual(len(labels["samples"][0]["outcomes"]), 6)
        self.assertFalse(labels["samples"][0]["targets"]["interval"]["mask"])
        self.assertEqual(labels["summary"]["interval_labels"], 0)

    def test_group_does_not_turn_invalid_collection_into_success(self):
        report = collection_report(invalid=True)
        value = launcher.plan(configuration(), "collect", "pilot", 1)
        value.update(gpu_lanes=1, planned_episodes=6)
        value["settings"].update(tasks=["hanging_mug"], seeds_per_task=1)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            folder = Path(temporary)
            local = folder / "lane-00/output/evaluation"
            local.mkdir(parents=True)
            (local / "report.json").write_text(json.dumps(report))
            configs = [{"local_scratch_dir": str(folder / "lane-00"),
                        "mechanism_checkpoint_root": str(folder / "checkpoints")}]
            state = launcher.finish_group(folder, folder, configs, value, [0],
                lambda reports, tasks, modes, count: collector.aggregate_reports(reports, tasks, count, 1, 2))
            saved = json.loads((folder / "report.json").read_text())
        self.assertEqual(state["status"], "error")
        self.assertFalse(saved["complete"])
        self.assertEqual(saved["recorded"], 6)
        self.assertEqual(saved["summary"]["invalid_counts"]["invalid_anchor_replay"], 1)

    def test_aggregation_error_retains_research_protocol_and_original_cause(self):
        value = launcher.plan(configuration(), "collect", "pilot", 4)
        cause = RuntimeError("original donor launch failure")
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            def broken(*args):
                raise ValueError("fingerprint mismatch")
            state = launcher.finish_group(temporary, temporary, [], value, [1], broken, primary_error=cause)
            saved = json.loads((Path(temporary) / "report.json").read_text())
        self.assertEqual(state["status"], "error")
        self.assertEqual(state["primary_error"], "RuntimeError: original donor launch failure")
        self.assertEqual(saved["protocol"], configuration()["research_protocol"]["protocol"])
        self.assertIn("fingerprint mismatch", saved["aggregation_error"])

    def test_bootstrap_set_and_hashes_are_complete(self):
        self.assertEqual(set(launcher.BOOTSTRAPS), {"dlc_robotwin.py", "dlc_robotwin_mechanism.py",
                                                  "dlc_robotwin_research.py"})
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = candidate(folder)
            launcher.verify_bootstraps(config, folder)
            packager.verify_candidate(folder)
            for name in launcher.BOOTSTRAPS:
                changed = copy.deepcopy(config)
                changed["bootstrap_sha256"].pop(name)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    launcher.verify_bootstraps(changed, folder)
            (folder / "dlc_robotwin_mechanism.py").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "Bootstrap"):
                launcher.verify_bootstraps(config, folder)
            with self.assertRaisesRegex(ValueError, "Bootstrap"):
                packager.verify_candidate(folder)

    def test_candidate_rejects_archive_and_manifest_digest_tampering(self):
        for key in ("project_sha256", "manifest"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                config = candidate(folder)
                if key == "manifest":
                    config["research_manifest"]["sha256"] = "0" * 64
                else:
                    config[key] = "0" * 64
                (folder / "job.json").write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    packager.verify_candidate(folder)

    def test_candidate_rejects_inline_protocol_and_unpack_scope_drift(self):
        for field in ("project_dir", "research_protocol"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                config = candidate(folder)
                if field == "project_dir":
                    config[field] = "/mnt/oss/users/zyh/should-never-unpack-here"
                else:
                    config[field]["collect_seed_start"] = 3500
                (folder / "job.json").write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    packager.verify_candidate(folder)

    def test_matching_external_bootstrap_hash_cannot_hide_source_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = candidate(folder)
            (folder / "dlc_robotwin.py").write_text("different pinned code\n")
            config["bootstrap_sha256"]["dlc_robotwin.py"] = launcher.checksum(folder / "dlc_robotwin.py")
            (folder / "job.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Source/bootstrap"):
                packager.verify_candidate(folder)

    def test_prepare_contains_only_local_release_artifacts_and_no_large_docs(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "candidate"
            config = packager.prepare(folder)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(packager.ARTIFACTS))
            self.assertEqual(len(packager.ARTIFACTS), 5)
            self.assertEqual(config["research_protocol"]["modes"], list(MODE_SPECS))
            base = json.loads(packager.BASE_JOB.read_text())
            for key in packager.REUSED_KEYS:
                self.assertEqual(config[key], base[key])
            self.assertEqual(config["project_dir"], "/tmp/robotwin2-full50-project")
            self.assertEqual(config["output_root"], "/mnt/oss/users/zyh/experiments/robotwin2-research-v1")
            with tarfile.open(folder / "project.tar.gz") as stream:
                docs = {p for p in stream.getnames() if "/docs/" in p}
                self.assertEqual(docs, {"robotwin2-full50-project/" + packager.DOCUMENT})
                self.assertIsNotNone(stream.getmember("robotwin2-full50-project/" + packager.MANIFEST))
                self.assertIsNotNone(stream.getmember("robotwin2-full50-project/tests/test_robotwin_research_deployment.py"))
                for member in stream.getmembers():
                    self.assertFalse(member.issym() or member.islnk())
                    self.assertNotIn("..", Path(member.name).parts)
            with self.assertRaisesRegex(ValueError, "exists"):
                packager.prepare(folder)

    def test_unsafe_output_scope_is_rejected_before_restoration(self):
        config = configuration()
        for scope in ("/mnt/oss/users/other/experiments/x", "/tmp/results",
                      "/mnt/oss/users/zyh/experiments/../not-experiments"):
            config["output_root"] = scope
            with self.subTest(scope=scope), patch.object(launcher, "verify_bootstraps"), \
                    patch.object(single, "prepare_runtime") as restore, self.assertRaises(ValueError):
                launcher.run(config, "evaluate", "pilot", 4)
            restore.assert_not_called()

    def test_documented_single_pilot_command_and_source_status(self):
        guide = (ROOT / packager.DOCUMENT).read_text()
        self.assertIn("--stage all --profile pilot --gpus 4", guide)
        self.assertIn("48", guide)
        self.assertIn("64", guide)
        self.assertIn("3000", guide)
        self.assertIn("4000", guide)
        self.assertIn("不构成未见任务泛化", guide)


if __name__ == "__main__":
    unittest.main()
