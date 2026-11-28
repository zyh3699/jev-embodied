"""Offline RoboTwin single-worker DLC entrypoint. Never installs in the GPU job."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen
import uuid

RESEARCH_MODULES = {
    "embodied_jev.robotwin_hierarchical_compare",
    "embodied_jev.robotwin_counterfactual_compare",
}
COUNTERFACTUAL_MODULE = "embodied_jev.robotwin_counterfactual_compare"


def evaluation_command(config, profile, project, output, sim, base):
    """Build an explicit module-specific CLI without starting services or GPUs."""
    settings = config["profiles"][profile]
    module = config.get("evaluation_module", "embodied_jev.robotwin_compare")
    allowed = {"embodied_jev.robotwin_compare", "embodied_jev.robotwin_mechanism_compare"} | RESEARCH_MODULES
    if module not in allowed:
        raise ValueError("Unknown evaluation entrypoint")
    command = [str(base / "venvs/phase2/bin/python"), "-m", module,
               "--output", str(output / "evaluation"), "--worker-python", sim,
               "--pi05-url", f"http://127.0.0.1:{config['pi05_port']}",
               "--tasks", *settings["tasks"], "--seeds-per-task", str(settings["seeds_per_task"]),
               "--max-steps", str(settings["max_steps"]), "--seed-budget", str(settings.get("seed_budget", 20))]
    if module != COUNTERFACTUAL_MODULE:
        command.extend(["--gate-url", f"http://127.0.0.1:{config['gate_port']}", "--warmup"])
    options = (("seed_start", "--seed-start"), ("task_config", "--task-config"),
               ("episode_timeout", "--episode-timeout"))
    if module != COUNTERFACTUAL_MODULE:
        options += (("sparse_interval", "--sparse-interval"),
                    ("random_replan_probability", "--random-replan-probability"),
                    ("continue_threshold", "--continue-threshold"),
                    ("evidence_threshold", "--evidence-threshold"))
    else:
        options += (("anchors_per_scene", "--anchors-per-scene"),
                    ("anchor_start_step", "--anchor-start-step"),
                    ("replicates", "--replicates"), ("phase", "--phase"))
    for key, flag in options:
        if key in settings:
            command.extend([flag, str(settings[key])])
    if settings.get("modes") and module != COUNTERFACTUAL_MODULE:
        command.extend(["--modes", *settings["modes"]])
    if settings.get("cases_manifest"):
        command.extend(["--cases-manifest", str(project / settings["cases_manifest"]),
                        "--cases-manifest-sha256", settings["cases_manifest_sha256"]])
    if settings.get("mechanism_checkpoint_root"):
        if module not in RESEARCH_MODULES | {"embodied_jev.robotwin_mechanism_compare"}:
            raise ValueError("Scene checkpoints require an audited evaluation module")
        expected = Path(config["output_root"]) / config["result_id"] / "checkpoints"
        if Path(settings["mechanism_checkpoint_root"]) != expected:
            raise ValueError("Scene checkpoint destination must belong to this lane")
        command.extend(["--checkpoint-root", str(expected)])
    flags = (("stable_case_order", "--stable-case-order"), ("compact_report", "--compact-report"),
             ("continue_preparation_errors", "--continue-preparation-errors"),
             ("continue_runtime_errors", "--continue-runtime-errors"))
    for key, flag in flags:
        if settings.get(key):
            command.append(flag)
    if module != COUNTERFACTUAL_MODULE:
        if profile == "smoke" or settings.get("require_gate_success"):
            command.append("--require-gate-success")
    elif settings.get("save_media"):
        command.append("--save-media")
    if module == COUNTERFACTUAL_MODULE and settings.get("warmup"):
        command.append("--warmup")
    return command


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def restore_project(config):
    destination_name = config.get("project_dir", "/tmp/robotwin2-project")
    if destination_name not in ("/tmp/robotwin2-project", "/tmp/robotwin2-full50-project"):
        raise ValueError("Unexpected task project destination")
    destination = Path(destination_name)
    expected = config["project_sha256"]
    marker = destination / ".source-archive-sha256"
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not marker.is_file() or marker.read_text().strip() != expected:
            raise ValueError("Existing task project differs; use a fresh container, do not overwrite")
        return destination
    archive = Path(config["project_archive"])
    if checksum(archive) != expected:
        raise ValueError("Code archive hash mismatch")
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            parts = Path(member.name).parts
            if not parts or parts[0] != destination.name or ".." in parts or Path(member.name).is_absolute():
                raise ValueError("Unexpected source archive member")
        stream.extractall(destination.parent, filter="data")
    marker.write_text(expected + "\n")
    return destination


def restore_sim(config, common):
    destination = Path("/tmp/robotwin2-runtime")
    def matching():
        marker = destination / "build-state.json"
        return (not destination.is_symlink() and marker.is_file() and
                json.loads(marker.read_text()).get("runtime_id") == config["sim_runtime_id"] and
                json.loads(marker.read_text()).get("build_complete") is True)
    if destination.exists() or destination.is_symlink():
        if not matching():
            raise ValueError("Existing simulation runtime differs or is incomplete; do not overwrite")
        return
    archive = Path(config["sim_archive"])
    if checksum(archive) != config["sim_sha256"]:
        raise ValueError("Simulation runtime archive hash mismatch")
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            common.validate_runtime_members([member], destination)
            stream.extract(member, destination.parent, filter="fully_trusted")
    if not matching():
        raise ValueError("Restored simulation runtime identity mismatch")


def runtime_environment(config, project, scratch):
    env = dict(os.environ)
    runtime, robotwin, base = Path("/tmp/robotwin2-runtime"), Path("/tmp/robotwin2/RoboTwin"), Path("/tmp/phase2-bootstrap")
    for key, folder in (("HF_HOME", "hf"), ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cuda"),
                        ("JAX_COMPILATION_CACHE_DIR", "jax"), ("TORCH_EXTENSIONS_DIR", "extensions"),
                        ("MPLCONFIGDIR", "matplotlib"), ("NUMBA_CACHE_DIR", "numba"), ("TMPDIR", "tmp")):
        path = scratch / folder
        path.mkdir(exist_ok=True)
        env[key] = str(path)
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1",
               ROBOTWIN_ROOT=str(robotwin), CUDA_HOME=str(runtime / "cuda"), CC="/usr/bin/gcc", CXX="/usr/bin/g++",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=".4", OMP_NUM_THREADS="2",
               OPENPI_DATA_HOME=str(base / "models-staging/openpi-runtime"),
               VK_ICD_FILENAMES=str(runtime / "graphics/nvidia_icd.json"),
               __EGL_VENDOR_LIBRARY_FILENAMES=str(runtime / "graphics/10_nvidia.json"),
               PYTHONPATH=os.pathsep.join(map(str, (project / "src", robotwin, robotwin / "XPolicyLab",
                    robotwin / "XPolicyLab/policy/Pi_05/openpi/src", Path(config["gate_source"])))),
               PATH=str(runtime / "sim/bin") + ":" + env.get("PATH", ""))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(runtime / "graphics/loader/usr/lib/x86_64-linux-gnu"),
                                                          str(runtime / "cuda/lib"), env.get("LD_LIBRARY_PATH"))))
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    return env


def prepare_runtime(config, *, debug_existing_base=False):
    if shutil.disk_usage("/tmp").free < 80 * 1024**3:
        raise ValueError("Need >=80 GiB task-local temporary disk; shared memory is not /tmp disk. Do not unpack onto OSS.")
    project = restore_project(config)
    sys.path.insert(0, str(project / "scripts"))
    import dlc_adaptive as common
    import stage_robotwin2
    base_config = {"runtime_dir": "/tmp/phase2-bootstrap", "runtime_id": "adaptive-cu121-candidate-20261018-v1",
                   "runtime_archive": config["base_archive"], "project_dir": str(project),
                   "runtime_lock": "deployment/adaptive/runtime-lock-cu12.json"}
    if debug_existing_base:
        if any(os.environ.get(k) for k in ("PAI_JOB_ID", "DLC_JOB_ID")):
            raise ValueError("DSW existing-base debug flag must not be used in a DLC task")
        print("DSW DEBUG: using existing read-only base; this does not verify DLC cold restoration", flush=True)
    else:
        print("Restoring pinned CUDA-12 base runtime", flush=True)
        if Path(config["base_archive"] + ".sha256").read_text().split()[0] != config["base_sha256"]:
            raise ValueError("Base runtime archive sidecar does not match pinned identity")
        common.restore_runtime(base_config)
    print("Restoring private RoboTwin simulation runtime", flush=True)
    restore_sim(config, common)
    print("Staging source and three asset ZIPs into task-local /tmp", flush=True)
    stage_robotwin2.stage(json.loads((project / "deployment/robotwin2/assets-lock.json").read_text()))
    return project


def run(config, profile, *, debug_existing_base=False, gpu_check_only=False, prepared=False):
    job_started = time.perf_counter()
    project = restore_project(config) if prepared else prepare_runtime(config, debug_existing_base=debug_existing_base)
    sys.path.insert(0, str(project / "scripts"))
    import dlc_adaptive as common
    if prepared:
        if not Path("/tmp/robotwin2/.assets-complete.json").is_file():
            raise ValueError("Parent has not completed task-local asset restoration")
        restore_sim(config, common)
        if debug_existing_base and any(os.environ.get(k) for k in ("PAI_JOB_ID", "DLC_JOB_ID")):
            raise ValueError("DSW debug must not be used in DLC")
    if config.get("local_scratch_dir"):
        scratch = Path(config["local_scratch_dir"])
        if not scratch.resolve().is_relative_to(Path("/tmp")):
            raise ValueError("Lane scratch must be task-local /tmp")
        scratch.mkdir()
    else:
        scratch = Path(tempfile.mkdtemp(prefix="robotwin2-job-", dir="/tmp"))
    output = scratch / "output"
    output.mkdir()
    (output / "restore-timing.json").write_text(json.dumps({"restore_and_asset_staging_seconds": time.perf_counter() - job_started}))
    env = runtime_environment(config, project, scratch)
    sim = "/tmp/robotwin2-runtime/sim/bin/python"
    base = Path("/tmp/phase2-bootstrap")
    children, handles = [], []
    status = 1
    job_id = config.get("result_id") or profile + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    if Path(job_id).name != job_id:
        raise ValueError("Expected a single safe result directory name")
    destination = Path(config["output_root"]) / job_id
    print("Results: " + str(destination), flush=True)
    try:
        (output / "job-config.json").write_text(json.dumps(config, indent=2))
        (output / "driver.json").write_text(json.dumps(common.driver_diagnostics(), indent=2))
        probes = {"simulation_torch": common.run_probe([sim, "-c", common.TORCH_CHECK], env=env)}
        # Render probe has its own explicit output schema, unlike primitive checks.
        render = subprocess.run([sim, str(project / "scripts/probe_robotwin_render.py"), "--render", "--report", str(output / "render.json")],
                                env=env, capture_output=True, text=True, timeout=120)
        probes["sapien_render"] = {"ok": render.returncode == 0, "stdout": render.stdout[-6000:], "stderr": render.stderr[-6000:]}
        (output / "gpu-checks.json").write_text(json.dumps(probes, indent=2))
        if not all(item["ok"] for item in probes.values()):
            raise RuntimeError("GPU/render self-test failed: " + json.dumps(probes))
        if gpu_check_only:
            status = 0
            return status
        needs_gate = config.get("evaluation_module") != COUNTERFACTUAL_MODULE
        for port in ((config["pi05_port"], config["gate_port"]) if needs_gate else (config["pi05_port"],)):
            common.port_free(port)
        gate_lock = json.loads((project / "deployment/adaptive/model-lock.json").read_text())
        servers = [
            ("pi05", str(base / "openpi/.venv/bin/python"), [str(project / "scripts/serve_robotwin_pi05.py"), "--model", config["pi05_model"], "--port", str(config["pi05_port"])]),
            ("gate", str(base / "venvs/vlm/bin/python"), [str(project / "scripts/serve_decider_vision.py"), "--model", config["gate_model"],
                "--revision", gate_lock["revision"], "--code-revision", gate_lock["code_revision"], "--port", str(config["gate_port"])])]
        if not needs_gate:
            servers = servers[:1]
        startup = {}
        for name, python, command in servers:
            log_path = output / f"{name}-service.log"
            log = log_path.open("x")
            handles.append(log)
            tick = time.perf_counter()
            process = subprocess.Popen([python, *command], env=env, cwd=project, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(process)
            port = config["pi05_port"] if name == "pi05" else config["gate_port"]
            def ready(port=port):
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                    return json.load(response).get("ready") is True
            common.wait_ready(process, ready, 900, name=name, log_path=log_path)
            startup[name] = time.perf_counter() - tick
        (output / "startup.json").write_text(json.dumps(startup, indent=2))
        command = evaluation_command(config, profile, project, output, sim, base)
        print(json.dumps({"evaluation_command": command}), flush=True)
        process = subprocess.Popen(command, env=env, cwd=project, start_new_session=True)
        children.append(process)
        status = process.wait()
        if status:
            raise RuntimeError("RoboTwin evaluation exited with status " + str(status))
        return status
    except Exception as exc:
        (output / "failure.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2))
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    finally:
        for child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        for handle in handles:
            handle.close()
        archive = scratch / "results.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=1) as stream:
            stream.add(output, arcname="output")
        # New mechanism lanes already contain their immutable per-scene bundles.
        incremental = config.get("evaluation_module") in RESEARCH_MODULES | {"embodied_jev.robotwin_mechanism_compare"}
        destination.mkdir(parents=True, exist_ok=incremental)
        if (destination / "results.tar.gz").exists():
            raise ValueError("Never overwrite a completed lane archive")
        shutil.copyfile(archive, destination / "results.tar.gz")
        if checksum(destination / "results.tar.gz") != checksum(archive):
            raise ValueError("Result archive upload verification failed")
        for name, source in (("report.json", output / "evaluation/report.json"), ("failure.json", output / "failure.json")):
            if source.is_file():
                shutil.copyfile(source, destination / name)
        (destination / "archive.json").write_text(json.dumps({"sha256": checksum(archive), "bytes": archive.stat().st_size,
            "debug_existing_base": debug_existing_base, "profile": profile, "exit_status": status,
            "job_wall_seconds": time.perf_counter() - job_started,
            "local_output": str(output), "scope": "DSW debug, not formal DLC" if debug_existing_base else "DLC task",
            "lane": config.get("lane")}, indent=2))
        print("Archived: " + str(destination), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", default="smoke")
    parser.add_argument("--debug-existing-base", action="store_true")
    parser.add_argument("--gpu-check-only", action="store_true")
    parser.add_argument("--prepared", action="store_true", help="Parent has already restored the shared task-local runtime")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(run(config, args.profile, debug_existing_base=args.debug_existing_base,
                         gpu_check_only=args.gpu_check_only, prepared=args.prepared))


if __name__ == "__main__":
    main()
