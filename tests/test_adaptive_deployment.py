import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import contextlib
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dlc_adaptive", ROOT / "scripts/dlc_adaptive.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
spec_builder = importlib.util.spec_from_file_location("adaptive_builder", ROOT / "scripts/build_dlc_compatible_runtime.py")
builder = importlib.util.module_from_spec(spec_builder)
with patch.dict(sys.modules, {"dlc_adaptive": launcher}):
    spec_builder.loader.exec_module(builder)


class DeploymentTests(unittest.TestCase):
    def test_frozen_development_and_holdout_tasks_do_not_overlap(self):
        manifests = [json.loads((ROOT / f"benchmarks/libero-adaptive-{name}.json").read_text())
                     for name in ("development", "holdout")]
        groups = [{(c["suite"], c["task_id"]) for c in m["cases"]} for m in manifests]
        self.assertFalse(groups[0] & groups[1])
        self.assertEqual([len(m["cases"]) for m in manifests], [12, 10])

    def test_existing_runtime_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sentinel = root / "user-owned"
            sentinel.write_text("untouched")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite or reuse"):
                launcher.restore_runtime({"runtime_dir": temporary, "runtime_id": "expected"})
            self.assertEqual(sentinel.read_text(), "untouched")

    def test_matching_runtime_is_reused_but_wrong_or_incomplete_version_is_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = {"runtime_dir": temporary, "runtime_id": "candidate-v1"}
            marker = Path(temporary) / launcher.RUNTIME_MARKER
            identity = {"runtime_root": temporary, "runtime_id": "candidate-v1", "build_complete": True}
            marker.write_text(json.dumps(identity))
            self.assertTrue(launcher.runtime_identity(config))
            launcher.restore_runtime(config)
            for changed in ({"runtime_id": "different"}, {"build_complete": False}, {"runtime_root": "/wrong"}):
                marker.write_text(json.dumps({**identity, **changed}))
                with self.assertRaises(ValueError):
                    launcher.restore_runtime(config)
            marker.write_text("not json")
            self.assertFalse(launcher.runtime_identity(config))

    def test_runtime_identity_also_checks_the_candidate_lock_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lock = root / "candidate.json"
            lock.write_text("{}")
            marker = root / launcher.RUNTIME_MARKER
            config = {"runtime_dir": temporary, "runtime_id": "v1", "project_dir": temporary,
                      "runtime_lock": "candidate.json"}
            marker.write_text(json.dumps({"runtime_id": "v1", "runtime_root": temporary,
                                          "build_complete": True, "candidate_lock_sha256": launcher.checksum(lock)}))
            self.assertTrue(launcher.runtime_identity(config))
            lock.write_text('{"changed":true}')
            self.assertFalse(launcher.runtime_identity(config))

    def test_platform_device_mask_is_preserved(self):
        config = json.loads((ROOT / "deployment/adaptive/job.json").read_text())
        original = {"CUDA_VISIBLE_DEVICES": "GPU-assigned-by-dlc", "LD_LIBRARY_PATH": "/driver/lib"}
        with patch.dict(launcher.os.environ, original, clear=True):
            env = launcher.runtime_environment(config, Path("/tmp/task-only"))
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], original["CUDA_VISIBLE_DEVICES"])
            self.assertEqual(dict(launcher.os.environ), original)
            self.assertEqual(env["TORCH_COMPILE_DISABLE"], "1")
            self.assertEqual(env["LD_LIBRARY_PATH"], "/driver/lib")

    def test_probe_requires_successful_process_and_explicit_ok(self):
        for code, payload, expected in ((0, {"ok": True}, True), (1, {"ok": True}, False),
                                        (0, {"ok": False, "backend": "cpu"}, False), (0, None, False)):
            stdout = "ADAPTIVE_PROBE_JSON=" + json.dumps(payload) if payload is not None else "no result"
            result = SimpleNamespace(returncode=code, stdout=stdout, stderr="")
            with patch.object(launcher.subprocess, "run", return_value=result):
                self.assertEqual(launcher.run_probe(["fake"])["ok"], expected)
        with patch.object(launcher.subprocess, "run", side_effect=subprocess.TimeoutExpired("fake", 1)):
            self.assertFalse(launcher.run_probe(["fake"])["ok"])

    def test_driver_diagnosis_is_not_a_model_or_runtime_check(self):
        probe = {"ok": True, "details": {"cuda_driver_api": 12020}}
        smi = SimpleNamespace(returncode=0, stdout="H20, 535.0, 97871 MiB", stderr="")
        with patch.object(launcher, "run_probe", return_value=probe) as run, \
                patch.object(launcher.subprocess, "run", return_value=smi):
            result = launcher.driver_diagnostics()
        self.assertEqual(result["cuda_driver"]["details"]["cuda_driver_api"], 12020)
        self.assertNotIn("torch", run.call_args.args[0][2])
        self.assertIn("no model loaded", result["scope"])

    def test_all_gpu_and_render_probes_must_pass(self):
        config = json.loads((ROOT / "deployment/adaptive/job.json").read_text())
        with patch.object(launcher, "run_probe", side_effect=[{"ok": True}, {"ok": False}, {"ok": True}]), \
                contextlib.redirect_stdout(io.StringIO()):
            result = launcher.gpu_checks(config, {})
        self.assertFalse(result["ready"])
        self.assertEqual(set(result["checks"]), {"decider_torch", "pi05_jax", "libero_egl"})

    def test_probe_snippets_compile_and_torch_cpu_fallback_fails(self):
        for code in (launcher.TORCH_CHECK, launcher.JAX_CHECK, launcher.EGL_CHECK):
            compile(code, "<probe>", "exec")
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, {"torch": fake}), self.assertRaisesRegex(AssertionError, "CPU fallback"):
            exec(launcher.TORCH_CHECK, {})

    def test_service_exit_includes_actual_error_and_exit_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "service.log"
            log.write_text("RuntimeError: NVIDIA driver too old")
            process = SimpleNamespace(poll=lambda: 7)
            capture = io.StringIO()
            with contextlib.redirect_stderr(capture), self.assertRaisesRegex(RuntimeError, "NVIDIA driver too old"):
                launcher.wait_ready(process, lambda: True, 10, name="Decider", log_path=log)
            self.assertIn("exit_code=7", capture.getvalue())

    def test_build_plan_is_pinned_and_never_writes_or_downloads(self):
        lock = builder.load_plan(ROOT / "deployment/adaptive/runtime-lock-cu12.json")
        with patch.object(Path, "write_text", side_effect=AssertionError("must not write")), \
                patch.object(builder.subprocess, "run", side_effect=AssertionError("must not execute")):
            commands = builder.commands(lock, "uv")
        self.assertIn("torch==2.5.1+cu121", lock["gate_requirements"])
        self.assertIn("--generate-hashes", commands[0])
        self.assertIn("--require-hashes", commands[2])

    def test_builder_refuses_existing_directory_or_broken_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "Do NOT delete"):
                builder.assert_fresh(root)
            link = root / "broken"
            link.symlink_to(root / "nonexistent")
            with self.assertRaises(ValueError):
                builder.assert_fresh(link)

    def test_build_requires_explicit_download_opt_in(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/build_dlc_compatible_runtime.py"), "--execute"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--allow-downloads", result.stderr)

    def test_experiment_settings_are_not_changed_by_runtime_repair(self):
        config = json.loads((ROOT / "deployment/adaptive/job.json").read_text())
        self.assertEqual((config["prefix_steps"], config["max_plan_steps"], config["continue_threshold"],
                          config["evidence_threshold"], config["visual_threshold"]), (5, 20, .8, .8, .03))
        self.assertEqual([config["profiles"][p]["max_steps"] for p in ("smoke", "development", "holdout")], [30, 500, 500])

    def test_diagnostics_mode_does_not_restore_or_start_any_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((ROOT / "deployment/adaptive/job.json").read_text())
            config.update(project_dir=str(ROOT), output_root=str(root / "out"))
            config_file = root / "job.json"
            config_file.write_text(json.dumps(config))
            (root / "scratch").mkdir()
            with patch.object(sys, "argv", ["launcher", "--config", str(config_file), "--diagnostics-only"]), \
                    patch.object(launcher, "driver_diagnostics", return_value={"cuda_driver": {"ok": True}}), \
                    patch.object(launcher.tempfile, "mkdtemp", return_value=str(root / "scratch")), \
                    patch.object(launcher, "restore_runtime") as restore, \
                    patch.object(launcher, "gpu_checks") as gpu, \
                    patch.object(launcher.subprocess, "Popen") as popen, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                launcher.main()
            self.assertEqual(stopped.exception.code, 0)
            restore.assert_not_called()
            gpu.assert_not_called()
            popen.assert_not_called()
            output = next((root / "out").iterdir())
            self.assertTrue((output / "driver-diagnostics.json").is_file())
            self.assertEqual(json.loads((output / "job-status.json").read_text())["mode"], "driver-diagnostics")

    def test_gpu_failure_is_saved_and_prevents_model_startup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((ROOT / "deployment/adaptive/job.json").read_text())
            config.update(project_dir=str(ROOT), output_root=str(root / "out"))
            config_file = root / "job.json"
            config_file.write_text(json.dumps(config))
            (root / "scratch").mkdir()
            with patch.object(sys, "argv", ["launcher", "--config", str(config_file)]), \
                    patch.object(launcher, "driver_diagnostics", return_value={"cuda_driver": {"ok": True}}), \
                    patch.object(launcher.tempfile, "mkdtemp", return_value=str(root / "scratch")), \
                    patch.object(launcher, "restore_runtime"), patch.object(launcher, "preflight", return_value={"ok": True}), \
                    patch.object(launcher, "gpu_checks", return_value={"ready": False, "checks": {}}), \
                    patch.object(launcher.subprocess, "Popen") as popen, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "No model service"):
                launcher.main()
            popen.assert_not_called()
            output = next((root / "out").iterdir())
            self.assertFalse(json.loads((output / "gpu-checks.json").read_text())["ready"])
            status = json.loads((output / "job-status.json").read_text())
            self.assertEqual(status["exit_code"], 1)
            self.assertEqual(status["error"]["type"], "RuntimeError")

    def test_archive_with_wrong_marker_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "runtime.tar.gz"
            marker = json.dumps({"runtime_id": "wrong", "runtime_root": "/tmp/phase2-bootstrap", "build_complete": True}).encode()
            with tarfile.open(archive, "w:gz") as stream:
                member = tarfile.TarInfo("phase2-bootstrap/" + launcher.RUNTIME_MARKER)
                member.size = len(marker)
                stream.addfile(member, io.BytesIO(marker))
            Path(str(archive) + ".sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
            original_exists = Path.exists
            def exists(path):
                return False if str(path) == "/tmp/phase2-bootstrap" else original_exists(path)
            with patch.object(Path, "exists", exists), patch.object(tarfile.TarFile, "extractall") as extract, \
                    self.assertRaisesRegex(ValueError, "identity does not match"):
                launcher.restore_runtime({"runtime_dir": "/tmp/phase2-bootstrap", "runtime_id": "expected", "runtime_archive": str(archive)})
            extract.assert_not_called()

    def test_valid_archive_marker_reaches_only_the_expected_restore_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "runtime.tar.gz"
            marker = json.dumps({"runtime_id": "v1", "runtime_root": "/tmp/phase2-bootstrap", "build_complete": True}).encode()
            with tarfile.open(archive, "w:gz") as stream:
                member = tarfile.TarInfo("phase2-bootstrap/" + launcher.RUNTIME_MARKER)
                member.size = len(marker)
                stream.addfile(member, io.BytesIO(marker))
            Path(str(archive) + ".sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
            original_exists = Path.exists
            def exists(path):
                return False if str(path) == "/tmp/phase2-bootstrap" else original_exists(path)
            with patch.object(Path, "exists", exists), patch.object(launcher, "runtime_identity", return_value=True), \
                    patch.object(tarfile.TarFile, "extractall") as extract:
                launcher.restore_runtime({"runtime_dir": "/tmp/phase2-bootstrap", "runtime_id": "v1", "runtime_archive": str(archive)})
            # Mock extraction: this unit test never creates the real /tmp runtime.
            extract.assert_called_once_with(Path("/tmp"), filter="fully_trusted")

    def test_gpu_check_only_does_not_start_models_even_after_successful_probes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((ROOT / "deployment/adaptive/job.json").read_text())
            config.update(project_dir=str(ROOT), output_root=str(root / "out"))
            config_file = root / "job.json"
            config_file.write_text(json.dumps(config))
            (root / "scratch").mkdir()
            with patch.object(sys, "argv", ["launcher", "--config", str(config_file), "--gpu-check-only"]), \
                    patch.object(launcher, "driver_diagnostics", return_value={"cuda_driver": {"ok": True}}), \
                    patch.object(launcher.tempfile, "mkdtemp", return_value=str(root / "scratch")), \
                    patch.object(launcher, "restore_runtime"), patch.object(launcher, "preflight", return_value={"ok": True}), \
                    patch.object(launcher, "gpu_checks", return_value={"ready": True, "checks": {}}), \
                    patch.object(launcher.subprocess, "Popen") as popen, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                launcher.main()
            self.assertEqual(stopped.exception.code, 0)
            popen.assert_not_called()

    def test_candidate_cannot_redirect_an_interpreter_outside_the_private_tree(self):
        lock = json.loads((ROOT / "deployment/adaptive/runtime-lock-cu12.json").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "candidate.json"
            path.write_text(json.dumps({**lock, "gate_python_relative": "../../global/bin/python"}))
            with self.assertRaisesRegex(ValueError, "Interpreter paths"):
                builder.load_plan(path)

    def test_verified_archive_rejects_relative_symlink_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "runtime.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                link = tarfile.TarInfo("phase2-bootstrap/venvs/escape")
                link.type, link.linkname = tarfile.SYMTYPE, "../../../outside"
                stream.addfile(link)
            Path(str(archive) + ".sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
            original_exists = Path.exists
            def exists(path):
                return False if str(path) == "/tmp/phase2-bootstrap" else original_exists(path)
            with patch.object(Path, "exists", exists), self.assertRaisesRegex(ValueError, "symlink escapes"):
                launcher.restore_runtime({"runtime_dir": "/tmp/phase2-bootstrap", "runtime_archive": str(archive)})


if __name__ == "__main__":
    unittest.main()
