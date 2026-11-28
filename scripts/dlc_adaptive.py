"""Start a single-worker, single-GPU DLC evaluation without cloud credentials.

Works from the same mounted files in DSW. Only this process's child services
are stopped. Never attaches to or terminates an existing model service.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen

RUNTIME_MARKER = "adaptive-runtime.json"


def runtime_identity(config):
    marker = Path(config["runtime_dir"]) / RUNTIME_MARKER
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text())
        matches = (record["runtime_id"] == config["runtime_id"]
                and record["runtime_root"] == config["runtime_dir"]
                and record.get("build_complete") is True)
        if config.get("runtime_lock"):
            lock = Path(config["project_dir"]) / config["runtime_lock"]
            matches = matches and lock.is_file() and record.get("candidate_lock_sha256") == checksum(lock)
        return matches
    except (OSError, ValueError, KeyError, TypeError):
        return False


def runtime_environment(config, tmp):
    """Child-local settings: no shell profiles, global caches or device-mask changes."""
    root, project = Path(config["runtime_dir"]), Path(config["project_dir"])
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               HF_HOME=str(tmp / "hf"), TMPDIR=str(tmp),
               XDG_CACHE_HOME=str(tmp / "cache"), CUDA_CACHE_PATH=str(tmp / "cuda-cache"),
               TRITON_CACHE_DIR=str(tmp / "triton"), TORCHINDUCTOR_CACHE_DIR=str(tmp / "torchinductor"),
               JAX_COMPILATION_CACHE_DIR=str(tmp / "jax-cache"), MPLCONFIGDIR=str(tmp / "matplotlib"),
               NUMBA_CACHE_DIR=str(tmp / "numba"),
               XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=".55",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
               LIBERO_CONFIG_PATH=str(root / "libero-config"),
               OPENPI_DATA_HOME=str(root / "models-staging/openpi-runtime"),
               PYTHONPATH=os.pathsep.join((str(project / "src"), config["gate_source"],
                                          str(root / "openpi/third_party/libero"))))
    env.setdefault("CUDA_VISIBLE_DEVICES", config["gpu"])
    if config.get("disable_torch_compile", False):
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["TORCHDYNAMO_DISABLE"] = "1"
    egl = root / "egl/10_nvidia.json"
    if egl.is_file():
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl)
    return env


def run_probe(command, *, env=None, timeout=120):
    """An isolated bounded probe. CPU fallback or timeout is never a GPU pass."""
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
        payload = None
        for line in result.stdout.splitlines():
            if line.startswith("ADAPTIVE_PROBE_JSON="):
                payload = json.loads(line.split("=", 1)[1])
        return {"ok": result.returncode == 0 and isinstance(payload, dict) and payload.get("ok") is True,
                "exit_code": result.returncode, "details": payload,
                "stdout_tail": result.stdout[-12000:], "stderr_tail": result.stderr[-12000:]}
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": type(exc).__name__, "message": str(exc)[:1000]}



def driver_diagnostics():
    code = '''import ctypes,json
lib=ctypes.CDLL("libcuda.so.1")
init=lib.cuInit(0)
value=ctypes.c_int()
status=lib.cuDriverGetVersion(ctypes.byref(value))
print("ADAPTIVE_PROBE_JSON="+json.dumps({"ok":init==0 and status==0,"cuInit":init,"cuDriverGetVersion_status":status,"cuda_driver_api":value.value}))
'''
    cuda = run_probe([sys.executable, "-c", code], timeout=20)
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=20)
        smi = {"exit_code": result.returncode, "stdout": result.stdout[-6000:], "stderr": result.stderr[-2000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        smi = {"error": type(exc).__name__, "message": str(exc)[:500]}
    return {"cuda_driver": cuda, "nvidia_smi": smi,
            "bootstrap_python": sys.version, "uv": shutil.which("uv"),
            "loader_environment": {key: os.environ.get(key) for key in
                ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")},
            "scope": "driver diagnosis only; no model loaded; not an experiment result"}


TORCH_CHECK = '''import json,torch
assert torch.cuda.is_available(), "CUDA unavailable; refusing CPU fallback"
assert torch.version.cuda and torch.version.cuda.startswith("12."), "Expected CUDA 12.x, not the legacy CUDA 13 runtime"
x=torch.ones((16,16),device="cuda",dtype=torch.bfloat16)
y=x@x
torch.cuda.synchronize()
assert bool(torch.isfinite(y).all()) and float(y.float().mean())==16., "GPU matmul mismatch"
print("ADAPTIVE_PROBE_JSON="+json.dumps({"ok":True,"torch":torch.__version__,"cuda":torch.version.cuda,"device":torch.cuda.get_device_name(0),"result":float(y.float().mean())}))
'''

JAX_CHECK = '''import json,jax,jax.numpy as jnp
devices=jax.devices("gpu")
assert devices and all(d.platform=="gpu" for d in devices), "JAX is not using GPU"
x=jax.device_put(jnp.ones((16,16),dtype=jnp.bfloat16),devices[0])
y=jax.jit(lambda a:a@a)(x).block_until_ready()
assert float(y.astype(jnp.float32).mean())==16., "JAX GPU result mismatch"
print("ADAPTIVE_PROBE_JSON="+json.dumps({"ok":True,"jax":jax.__version__,"backend":jax.default_backend(),"devices":[str(d) for d in devices]}))
'''

EGL_CHECK = '''import json,mujoco
m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>')
d=mujoco.MjData(m)
mujoco.mj_forward(m,d)
with mujoco.Renderer(m,height=32,width=32) as r:
 r.update_scene(d)
 pixels=r.render()
 assert pixels.shape==(32,32,3)
print("ADAPTIVE_PROBE_JSON="+json.dumps({"ok":True,"mujoco":mujoco.__version__,"image_shape":list(pixels.shape)}))
'''


def gpu_checks(config, env):
    binaries = paths(config)
    checks = {}
    for name, binary, code in (("decider_torch", binaries["gate"], TORCH_CHECK),
                               ("pi05_jax", binaries["pi05"], JAX_CHECK),
                               ("libero_egl", binaries["worker"], EGL_CHECK)):
        checks[name] = run_probe([str(binary), "-c", code], env=env)
        print(json.dumps({"gpu_check": name, **checks[name]}), flush=True)
    return {"ready": all(item["ok"] for item in checks.values()), "checks": checks,
            "scope": "GPU primitives and EGL only; real model forwards and co-residency still require smoke"}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paths(config):
    root = Path(config["runtime_dir"])
    return {"runner": root / "venvs/phase2/bin/python", "worker": root / "venvs/libero/bin/python",
            "pi05": root / "openpi/.venv/bin/python", "gate": root / "venvs/vlm/bin/python"}


def preflight(config, require_runtime=True):
    project = Path(config["project_dir"])
    lock = json.loads((project / "deployment/adaptive/model-lock.json").read_text())
    checks = {
        "project": (project / "src/embodied_jev/adaptive_compare.py").is_file(),
        "pi05_params": (Path(config["pi05_model"]) / "params").is_dir(),
        "pi05_assets": (Path(config["pi05_model"]) / "assets").is_dir(),
        "decider_code": (Path(config["gate_source"]) / "decider/vision/model.py").is_file(),
        "decider_code_revision": (Path(config["gate_source"]) / ".source-revision").is_file(),
    }
    if checks["decider_code_revision"]:
        checks["decider_code_revision"] = (Path(config["gate_source"]) / ".source-revision").read_text().strip() == lock["code_revision"]
    for item in lock["files"]:
        path = Path(config["gate_model"]) / item["path"]
        checks["model:" + item["path"]] = path.is_file() and path.stat().st_size == item["size"]
    if require_runtime:
        checks["runtime_identity"] = runtime_identity(config)
        for key, path in paths(config).items():
            checks["python:" + key] = path.is_file() and os.access(path, os.X_OK)
    else:
        archive = Path(config["runtime_archive"])
        checks["runtime_archive"] = archive.is_file()
        checksum_file = Path(str(archive) + ".sha256")
        checks["runtime_archive_checksum"] = checksum_file.is_file()
        if checks["runtime_archive_checksum"]:
            text = checksum_file.read_text().split()
            checks["runtime_archive_checksum"] = bool(text) and len(text[0]) == 64 and all(c in "0123456789abcdef" for c in text[0])
    print(json.dumps({"preflight": checks, "ready": all(checks.values()),
                      "scope": "files_only", "gpu_verified": False}, indent=2), flush=True)
    return checks


def validate_runtime_members(members, destination):
    for member in members:
        name = Path(member.name)
        if not name.parts or name.is_absolute() or ".." in name.parts or name.parts[0] != destination.name:
            raise ValueError("Unexpected runtime archive member")
        if member.isdev() or member.isfifo():
            raise ValueError("Unexpected device or pipe in runtime archive")
        if member.issym() or member.islnk():
            # Runtime symlinks may be absolute but must remain inside the
            # self-contained runtime (Python interpreters and venv libs).
            target = Path(member.linkname)
            if target.is_absolute():
                resolved = Path(os.path.normpath(target))
            else:
                parent = destination.parent if member.islnk() else destination.parent / name.parent
                resolved = Path(os.path.normpath(parent / target))
            if not resolved.is_relative_to(destination):
                raise ValueError("Runtime symlink escapes its designated directory")


def restore_runtime(config):
    destination = Path(config["runtime_dir"])
    if destination.is_symlink():
        raise ValueError("Runtime root must not be a symlink")
    if destination.exists():
        if not runtime_identity(config):
            raise ValueError("Existing runtime is unmarked, incomplete or a different version; refusing to overwrite or reuse it. Use a fresh dedicated container.")
        return
    # The archived venvs contain absolute interpreter paths. Restore only to their
    # recorded /tmp path, without touching any pre-existing installation.
    if str(destination) != "/tmp/phase2-bootstrap":
        raise ValueError("The archived runtime requires /tmp/phase2-bootstrap")
    archive = Path(config["runtime_archive"])
    expected = Path(str(archive) + ".sha256").read_text().split()[0]
    if len(expected) != 64 or checksum(archive) != expected:
        raise ValueError("Runtime archive SHA-256 mismatch")
    with tarfile.open(archive) as tar:
        validate_runtime_members(tar.getmembers(), destination)
        markers = [m for m in tar.getmembers() if m.name == destination.name + "/" + RUNTIME_MARKER]
        if len(markers) != 1 or not markers[0].isfile() or markers[0].size > 65536:
            raise ValueError("Runtime archive lacks a valid version marker")
        record = json.load(tar.extractfile(markers[0]))
        if (record.get("runtime_id") != config["runtime_id"] or record.get("runtime_root") != str(destination)
                or record.get("build_complete") is not True):
            raise ValueError("Runtime archive identity does not match job configuration")
        # This archive is an explicitly SHA-256 verified private runtime, not an
        # arbitrary user-supplied archive. Its absolute venv symlinks are required.
        tar.extractall(destination.parent, filter="fully_trusted")
    if not runtime_identity(config):
        raise ValueError("Restored runtime identity check failed")


def port_free(port):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def service_failure(process, name, log_path, reason):
    tail = ""
    if log_path is not None and Path(log_path).is_file():
        with Path(log_path).open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 16000))
            tail = stream.read().decode("utf-8", errors="replace")
    message = f"{name}: {reason}; exit_code={process.poll()}; log={log_path}\n{tail}"
    print(message, file=sys.stderr, flush=True)
    return message


def wait_ready(process, probe, timeout, *, name="Model service", log_path=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(service_failure(process, name, log_path, "exited during startup"))
        try:
            if probe():
                return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(service_failure(process, name, log_path, "startup timed out"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--profile", choices=["smoke", "development", "holdout"], default="smoke")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight-only", action="store_true", help="Files only; never claims GPU readiness")
    action.add_argument("--diagnostics-only", action="store_true", help="Record the actual node driver without restoring runtime or loading models")
    action.add_argument("--gpu-check-only", action="store_true", help="Restore the selected runtime and test Torch/JAX GPU operations and EGL, not models")
    parser.add_argument("--require-runtime", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.preflight_only:
        checks = preflight(config, require_runtime=args.require_runtime)
        raise SystemExit(0 if all(checks.values()) else 2)
    if os.environ.get("RANK", "0") != "0" or os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("This experiment requires one Worker node and one process, not torchrun")
    project = Path(config["project_dir"])
    profile = config["profiles"][args.profile]
    lock = json.loads((project / "deployment/adaptive/model-lock.json").read_text())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    label = "driver-diagnostics" if args.diagnostics_only else "gpu-check" if args.gpu_check_only else args.profile
    output = Path(config["output_root"]) / (label + "-" + stamp + "-" + str(os.getpid()))
    output.mkdir(parents=True, exist_ok=False)
    (output / "job-config.json").write_text(json.dumps(config, indent=2) + "\n")
    tmp = Path(tempfile.mkdtemp(prefix="jev-adaptive-"))
    env = runtime_environment(config, tmp)
    binaries = paths(config)
    children, logs, startup_seconds = [], [], {}

    def cleanup(*_):
        for child in reversed(children):
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    continue
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        for stream in logs:
            stream.close()

    def stop_handler(signum, frame):
        cleanup()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    status, failure = 1, None
    try:
        driver = driver_diagnostics()
        (output / "driver-diagnostics.json").write_text(json.dumps(driver, indent=2) + "\n")
        print(json.dumps({"driver_diagnostics": driver}), flush=True)
        if args.diagnostics_only:
            status = 0 if driver["cuda_driver"]["ok"] else 2
            raise SystemExit(status)
        restore_runtime(config)
        if not all(preflight(config).values()):
            raise RuntimeError("Missing mounted assets or runtime; refusing to download inside a GPU job")
        checks = gpu_checks(config, env)
        (output / "gpu-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        if not checks["ready"]:
            raise RuntimeError("GPU/EGL self-test failed; inspect gpu-checks.json and the probe output above. No model service was started.")
        if args.gpu_check_only:
            status = 0
            raise SystemExit(status)
        for port in (config["pi05_port"], config["gate_port"]):
            port_free(port)
        gate_log = (output / "decider-service.log").open("x")
        logs.append(gate_log)
        started = time.monotonic()
        gate = subprocess.Popen([str(binaries["gate"]), str(project / "scripts/serve_decider_vision.py"),
            "--model", config["gate_model"], "--revision", lock["revision"], "--code-revision", lock["code_revision"],
            "--port", str(config["gate_port"])], env=env, stdout=gate_log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(gate)
        def gate_probe():
            with urlopen(f"http://127.0.0.1:{config['gate_port']}/health", timeout=2) as response:
                return json.load(response).get("ready") is True
        wait_ready(gate, gate_probe, config["startup_timeout"], name="Decider", log_path=output / "decider-service.log")
        startup_seconds["decider"] = time.monotonic() - started
        pi_log = (output / "pi05-service.log").open("x")
        logs.append(pi_log)
        started = time.monotonic()
        pi = subprocess.Popen([str(binaries["pi05"]), "scripts/serve_policy.py", "--port", str(config["pi05_port"]),
            "policy:checkpoint", "--policy.config=pi05_libero", "--policy.dir=" + config["pi05_model"]],
            cwd=Path(config["runtime_dir"]) / "openpi", env=env, stdout=pi_log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(pi)
        def pi_probe():
            with socket.create_connection(("127.0.0.1", config["pi05_port"]), timeout=2):
                return True
        wait_ready(pi, pi_probe, config["startup_timeout"], name="pi0.5", log_path=output / "pi05-service.log")
        startup_seconds["pi05"] = time.monotonic() - started
        (output / "startup-timing.json").write_text(json.dumps(startup_seconds, indent=2) + "\n")
        command = [str(binaries["runner"]), "-m", "embodied_jev.cli", "adaptive-compare",
            "--manifest", str(project / profile["manifest"]), "--output", str(output / "evaluation"),
            "--worker-python", str(binaries["worker"]), "--pi05-port", str(config["pi05_port"]),
            "--gate-url", f"http://127.0.0.1:{config['gate_port']}", "--modes", *profile["modes"],
            "--max-steps", str(profile["max_steps"]), "--timeout", str(profile["timeout"])]
        for key in ("prefix_steps", "max_plan_steps", "continue_threshold", "evidence_threshold", "visual_threshold"):
            command.extend(["--" + key.replace("_", "-"), str(config[key])])
        for key in ("experimental_continue_threshold", "experimental_evidence_threshold", "compact_tile_size",
                    "sparse_audit_interval", "warmup_calls"):
            if key in config:
                command.extend(["--" + key.replace("_", "-"), str(config[key])])
        print(json.dumps({"output": str(output), "command": command}), flush=True)
        run_log = (output / "evaluation.log").open("x")
        logs.append(run_log)
        runner = subprocess.Popen(command, cwd=project, env=env, stdout=run_log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        children.append(runner)
        status = runner.wait()
        if (output / "evaluation/report.json").is_file():
            report = json.loads((output / "evaluation/report.json").read_text())
            (output / "media").mkdir()
            groups = {}
            for row in report["rows"]:
                if row.get("frames"):
                    groups.setdefault(row["id"], []).append(output / "evaluation" / f"{row['id']}--{row['mode']}")
            for case_id, episodes in groups.items():
                result = subprocess.run([str(binaries["runner"]), str(project / "scripts/render_phase2_comparison.py"),
                    "--episodes", *map(str, episodes), "--output", str(output / "media" / case_id),
                    "--speed", "16", "--fps", "8"], env=env, cwd=project)
                if result.returncode:
                    print("Media rendering failed for " + case_id, file=sys.stderr, flush=True)
                    status = status or 3
    except Exception as exc:
        status = status or 1
        failure = {"type": type(exc).__name__, "message": str(exc)[-18000:]}
        raise
    finally:
        cleanup()
        (output / "job-status.json").write_text(json.dumps({"exit_code": status, "profile": args.profile,
            "mode": label, "runtime_id": config.get("runtime_id"), "error": failure,
            "startup_seconds": startup_seconds,
            "note": "Code 0 means protocol completed, not every task succeeded. See report.json."}, indent=2) + "\n")
        print("Results: " + str(output), flush=True)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
