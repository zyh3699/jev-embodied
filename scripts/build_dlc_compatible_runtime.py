"""Build a CUDA-12 candidate in a FRESH dedicated container, never in the live DSW tree.

Default mode prints a plan without writing files or downloading anything.
--execute --allow-downloads is explicit opt-in to multi-GB dependency downloads.
The inherited venvs have absolute paths: they are restored, NOT renamed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True
from dlc_adaptive import RUNTIME_MARKER, checksum, run_probe, validate_runtime_members

ROOT = Path(__file__).resolve().parents[1]


def load_plan(lock_path):
    lock = json.loads(lock_path.read_text())
    root = Path(lock["runtime_root"])
    if root != Path("/tmp/phase2-bootstrap"):
        raise ValueError("The pinned base archive requires /tmp/phase2-bootstrap; do not relocate inherited venvs")
    if (lock["python_relative"] != "python/cpython-3.11.16-linux-x86_64-gnu/bin/python3.11"
            or lock["gate_python_relative"] != "venvs/vlm/bin/python"):
        raise ValueError("Interpreter paths must match the reviewed private-runtime layout")
    output = Path(lock["output_archive"])
    if output.parent != Path("/mnt/oss/users/zyh/runtime"):
        raise ValueError("Output must stay in the user's personal runtime directory")
    if not lock.get("runtime_id") or not lock["gate_requirements"]:
        raise ValueError("A versioned candidate and exact gate requirements are required")
    for requirement in lock["gate_requirements"]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*==[A-Za-z0-9][A-Za-z0-9.+_-]*", requirement):
            raise ValueError("Candidate requirements must be exact public package pins")
    if lock["default_index"] != "https://pypi.org/simple" or lock["torch_index"] != "https://download.pytorch.org/whl/cu121":
        raise ValueError("Only the explicitly reviewed official public indexes are supported")
    return lock


def assert_fresh(root):
    if root.exists() or root.is_symlink():
        raise ValueError("Runtime already exists. Do NOT delete the running DSW environment. Use a new dedicated container.")


def commands(lock, uv):
    root = Path(lock["runtime_root"])
    python = root / lock["python_relative"]
    gate = root / lock["gate_python_relative"]
    indexes = ["--default-index", lock["default_index"], "--index", lock["torch_index"],
               "--index-strategy", "unsafe-best-match"]
    # Both indexes are public official repositories. Compile resolves once, then
    # hash-locked sync installs that exact resolution; no floating torch upgrade.
    return [
        [uv, "pip", "compile", "--python", str(python), "--generate-hashes",
         str(root / "gate-requirements.in"), "--output-file", str(root / "gate-requirements.lock"), *indexes],
        [uv, "venv", "--python", str(python), str(gate.parent.parent)],
        [uv, "pip", "sync", "--python", str(gate), "--require-hashes",
         str(root / "gate-requirements.lock"), *indexes],
        [uv, "pip", "check", "--python", str(gate)],
    ]


def build(lock_path, config_path, uv="uv"):
    lock = load_plan(lock_path)
    config = json.loads(config_path.read_text())
    for key, expected in (("runtime_dir", lock["runtime_root"]), ("runtime_id", lock["runtime_id"]),
                          ("runtime_archive", lock["output_archive"])):
        if config.get(key) != expected:
            raise ValueError("Job/candidate mismatch: " + key)
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise ValueError("Build only in the target Linux x86_64 container, not on the Mac")
    root = Path(lock["runtime_root"])
    assert_fresh(root)
    output = Path(lock["output_archive"])
    if any(p.exists() or p.is_symlink() for p in (output, Path(str(output) + ".partial"),
                               Path(str(output) + ".json"), Path(str(output) + ".sha256"))):
        raise ValueError("Candidate output already exists; choose a new version rather than overwrite it")
    binary = shutil.which(uv)
    if not binary:
        raise ValueError("uv is missing. Supply an existing uv using --uv; do not install globally")
    archive = Path(lock["base_archive"])
    if checksum(archive) != lock["base_archive_sha256"]:
        raise ValueError("Pinned base archive checksum mismatch")
    # Verify every archive member before creating any runtime directory.
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        validate_runtime_members(members, root)
        expanded = sum(m.size for m in members if m.isfile())
        if shutil.disk_usage(root.parent).free < expanded + 12 * 1024**3:
            raise ValueError("Insufficient /tmp space for the base plus dependency resolution and the new gate")
        assert_fresh(root)
        root.mkdir(exist_ok=False)
        claim = {"runtime_id": lock["runtime_id"], "runtime_root": str(root), "build_complete": False,
                 "base_archive_sha256": lock["base_archive_sha256"], "gpu_validated": False}
        (root / RUNTIME_MARKER).write_text(json.dumps(claim, indent=2) + "\n")
        tar.extractall(root.parent, filter="fully_trusted")
    # Only this builder-created fresh environment is replaced; source archive,
    # live DSW installations and global Python are never modified.
    old_gate = root / "venvs/vlm"
    backup = root / "venvs/vlm-cu13-unused"
    if not old_gate.is_dir() or backup.exists():
        raise ValueError("Unexpected base layout; preserving all files for inspection")
    old_gate.rename(backup)
    (root / "gate-requirements.in").write_text("\n".join(lock["gate_requirements"]) + "\n")
    scratch = Path(tempfile.mkdtemp(prefix="jev-adaptive-build-"))
    env = dict(os.environ)
    for key in ("UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_INDEX_STRATEGY",
                "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL"):
        env.pop(key, None)
    env.update(UV_CACHE_DIR=str(scratch / "uv-cache"), UV_NO_CONFIG="true",
               UV_PYTHON_DOWNLOADS="never", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=config["gate_source"], TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1",
               XDG_CACHE_HOME=str(scratch / "cache"), HF_HOME=str(scratch / "hf"))
    for command in commands(lock, binary):
        print(json.dumps({"build_command": command}), flush=True)
        subprocess.run(command, env=env, check=True)
    code = '''import json,torch,transformers,torchvision,fastapi,uvicorn,httpx
from decider.vision import VisionDecisionModel
from decider.infer import Example,Q
assert torch.__version__=="2.5.1+cu121" and torch.version.cuda=="12.1"
assert transformers.__version__=="5.18.0"
print("ADAPTIVE_PROBE_JSON="+json.dumps({"ok":True,"torch":torch.__version__,"cuda":torch.version.cuda,"transformers":transformers.__version__,"scope":"CPU imports only; no weights loaded"}))
'''
    gate_python = str(root / lock["gate_python_relative"])
    probe = run_probe([gate_python, "-c", code], env=env, timeout=180)
    (root / "gate-import-check.json").write_text(json.dumps(probe, indent=2) + "\n")
    if not probe["ok"]:
        raise RuntimeError("Candidate CPU imports failed; not packaging it. " + json.dumps(probe))
    installed = subprocess.check_output([binary, "pip", "freeze", "--python", gate_python], env=env, text=True)
    (root / "gate-installed.txt").write_text(installed)
    claim.update(build_complete=True, candidate_lock_sha256=checksum(lock_path),
                 gate_transitive_lock_sha256=checksum(root / "gate-requirements.lock"),
                 validation_status="CPU-imports-only; GPU and model smoke NOT validated")
    (root / RUNTIME_MARKER).write_text(json.dumps(claim, indent=2) + "\n")
    subprocess.run([sys.executable, str(ROOT / "scripts/package_adaptive_runtime.py"),
                    "--runtime", str(root), "--runtime-id", lock["runtime_id"],
                    "--output", lock["output_archive"]], env=env, check=True)
    print(json.dumps({"built": True, "archive": lock["output_archive"], "gpu_validated": False,
                      "scratch_preserved": str(scratch), "next": "Submit gpu-check-only and smoke on the actual DLC node"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "deployment/adaptive/runtime-lock-cu12.json")
    parser.add_argument("--config", type=Path, default=ROOT / "deployment/adaptive/job.json")
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-downloads", action="store_true")
    args = parser.parse_args()
    lock = load_plan(args.lock)
    if not args.execute:
        print(json.dumps({"plan_only": True, "runtime_id": lock["runtime_id"], "root": lock["runtime_root"],
                          "archive": lock["output_archive"], "commands": commands(lock, args.uv),
                          "downloads_started": False,
                          "warning": "Multi-GB downloads and a fresh dedicated container are required for execution; no GPU/model compatibility has been validated."}, indent=2))
        return
    if not args.allow_downloads:
        parser.error("Execution downloads large dependencies. Obtain approval and pass --allow-downloads explicitly.")
    build(args.lock, args.config, args.uv)


if __name__ == "__main__":
    main()

