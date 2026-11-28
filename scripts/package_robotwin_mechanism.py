"""Prepare, verify, then explicitly publish an immutable four-object release."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
import tarfile

from dlc_robotwin_mechanism import BOOTSTRAPS, EVALUATION_MODULE, checksum, profile_settings
from package_robotwin_dlc import keep, publish

ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path("/mnt/oss/users/zyh/releases/jev-robotwin2-mechanism-20261107-v1")
OUTPUT = "/mnt/oss/users/zyh/experiments/robotwin2-mechanism-v1"
BASE_JOB = ROOT / "docs/results/robotwin2-full50-preparation-20261021/dlc-job.json"
MANIFEST = "benchmarks/robotwin2-mechanism-hard8.json"
SELECTION = "docs/results/robotwin2-mechanism-preparation-20261107/task-selection.json"
DOCUMENT = "docs/ROBOTWIN2_MECHANISM_DLC.md"
ARTIFACTS = ("project.tar.gz", "job.json", *BOOTSTRAPS)
REUSED_KEYS = ("sim_archive", "sim_sha256", "sim_runtime_id", "base_archive", "base_sha256",
               "pi05_model", "gate_model", "gate_source", "pi05_port", "gate_port")


def source_modes():
    """Read MODE_SPECS keys without importing httpx or any robot dependencies."""
    module = ast.parse((ROOT / "src/embodied_jev/robotwin_mechanism.py").read_text())
    for node in module.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODE_SPECS" for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                break
            names = [ast.literal_eval(key) for key in node.value.keys]
            if len(names) == 8 and len(set(names)) == 8 and "pi05-native" in names:
                return names
            break
    raise ValueError("Expected eight literal MODE_SPECS keys in mechanism source")


def prepare(destination, base_job=BASE_JOB):
    destination, base_job = Path(destination), Path(base_job)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Candidate exists; use a new task-local directory")
    base = json.loads(base_job.read_text())
    protocol = json.loads((ROOT / MANIFEST).read_text())
    selection = json.loads((ROOT / SELECTION).read_text())
    if (protocol["tasks"] != selection["selected_tasks"] or
            protocol["source_report_sha256"] != selection["source_report_sha256"] or
            selection["baseline_mode"] != "pi05-native" or selection["evaluation_plan"]["overlap_count"] != 0):
        raise ValueError("Native-only task selection metadata mismatch")
    modes = source_modes()
    config = {key: base[key] for key in REUSED_KEYS}
    config.update(project_archive=str(RELEASE / "project.tar.gz"), project_dir="/tmp/robotwin2-full50-project",
                  output_root=OUTPUT, evaluation_module=EVALUATION_MODULE,
                  mechanism_protocol=protocol, modes=modes,
                  bootstrap_sha256={name: checksum(ROOT / "scripts" / name) for name in BOOTSTRAPS},
                  mechanism_manifest={"path": MANIFEST, "sha256": checksum(ROOT / MANIFEST)},
                  selection_metadata={"path": SELECTION, "sha256": checksum(ROOT / SELECTION)},
                  reused_job={"path": str(base_job), "sha256": checksum(base_job)})
    config["profiles"] = {name: profile_settings(config, name) for name in ("smoke", "full")}
    destination.mkdir(parents=True, exist_ok=False)
    archive = destination / "project.tar.gz"
    with tarfile.open(archive, "x:gz", compresslevel=1) as stream:
        for name in ("src", "scripts", "tests", "deployment", "benchmarks", "pyproject.toml", "README.md", "LICENSE",
                     DOCUMENT, SELECTION):
            stream.add(ROOT / name, arcname="robotwin2-full50-project/" + name, filter=keep)
    config["project_sha256"] = checksum(archive)
    (destination / "job.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in BOOTSTRAPS:
        with (ROOT / "scripts" / name).open("rb") as reader, (destination / name).open("xb") as writer:
            import shutil
            shutil.copyfileobj(reader, writer)
    verify_candidate(destination)
    print(json.dumps({"candidate": str(destination), "release": str(RELEASE),
                      "project_sha256": config["project_sha256"], "objects": list(ARTIFACTS),
                      "planned_scenes": 40, "planned_episodes": 320, "published": False}, indent=2), flush=True)
    return config


def verify_candidate(source):
    source = Path(source)
    config = json.loads((source / "job.json").read_text())
    if (config["project_archive"] != str(RELEASE / "project.tar.gz") or config["output_root"] != OUTPUT or
            config["project_dir"] != "/tmp/robotwin2-full50-project" or
            config["evaluation_module"] != EVALUATION_MODULE or
            checksum(source / "project.tar.gz") != config["project_sha256"] or
            set(config["bootstrap_sha256"]) != set(BOOTSTRAPS)):
        raise ValueError("Candidate identity or source hash mismatch")
    for name in BOOTSTRAPS:
        if checksum(source / name) != config["bootstrap_sha256"][name]:
            raise ValueError("Bootstrap hash mismatch: " + name)
    with tarfile.open(source / "project.tar.gz") as stream:
        for member in stream.getmembers():
            parts = Path(member.name).parts
            if not parts or parts[0] != "robotwin2-full50-project" or ".." in parts or Path(member.name).is_absolute():
                raise ValueError("Unsafe source archive member")
        for name in BOOTSTRAPS:
            with stream.extractfile("robotwin2-full50-project/scripts/" + name) as member:
                if member.read() != (source / name).read_bytes():
                    raise ValueError("Bootstrap/source mismatch: " + name)
        for key in ("mechanism_manifest", "selection_metadata"):
            item = config[key]
            with stream.extractfile("robotwin2-full50-project/" + item["path"]) as member:
                import hashlib
                if hashlib.sha256(member.read()).hexdigest() != item["sha256"]:
                    raise ValueError("Packaged selection artifact mismatch: " + key)
    return config


def publish_candidate(source):
    source = Path(source)
    config = verify_candidate(source)
    if RELEASE.exists() or RELEASE.is_symlink():
        raise ValueError("Existing release is immutable; never overwrite")
    for name in ("base", "sim"):
        sidecar = Path(config[name + "_archive"] + ".sha256")
        if sidecar.read_text().split()[0] != config[name + "_sha256"]:
            raise ValueError("Pinned runtime sidecar mismatch: " + name)
    RELEASE.mkdir(parents=True, exist_ok=False)
    for name in ARTIFACTS:
        publish(source / name, RELEASE / name)
    print(json.dumps({"published": str(RELEASE), "project_sha256": config["project_sha256"],
                      "objects": list(ARTIFACTS)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path)
    action.add_argument("--publish", type=Path)
    parser.add_argument("--base-job", type=Path, default=BASE_JOB)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.base_job)
    else:
        publish_candidate(args.publish)


if __name__ == "__main__":
    main()
