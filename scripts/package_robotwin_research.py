"""Build a local immutable research release; never starts a model or DLC job."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from dlc_robotwin_research import BOOTSTRAPS, checksum, plan
from package_robotwin_dlc import keep
from package_robotwin_mechanism import REUSED_KEYS

ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path("/mnt/oss/users/zyh/releases/jev-robotwin2-research-20261113-v1")
OUTPUT = "/mnt/oss/users/zyh/experiments/robotwin2-research-v1"
MANIFEST = "benchmarks/robotwin2-research.json"
DOCUMENT = "docs/ROBOTWIN2_RESEARCH_DLC.md"
BASE_JOB = ROOT / "docs/results/robotwin2-full50-preparation-20261021/dlc-job.json"
ARTIFACTS = ("project.tar.gz", "job.json", *BOOTSTRAPS)


def source_modes():
    module = ast.parse((ROOT / "src/embodied_jev/robotwin_hierarchical.py").read_text())
    for node in module.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODE_SPECS" for t in node.targets):
            return [ast.literal_eval(key) for key in node.value.keys]
    raise ValueError("Missing literal MODE_SPECS")


def prepare(destination, base_job=BASE_JOB):
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Candidate already exists; never overwrite a prepared release")
    base = json.loads(Path(base_job).read_text())
    protocol = json.loads((ROOT / MANIFEST).read_text())
    if protocol["modes"] != source_modes():
        raise ValueError("Protocol and runner modes differ")
    config = {key: base[key] for key in REUSED_KEYS}
    config.update(project_archive=str(RELEASE / "project.tar.gz"), project_dir="/tmp/robotwin2-full50-project",
                  output_root=OUTPUT, research_protocol=protocol,
                  research_manifest={"path": MANIFEST, "sha256": checksum(ROOT / MANIFEST)},
                  bootstrap_sha256={name: checksum(ROOT / "scripts" / name) for name in BOOTSTRAPS},
                  source_status="Frozen-weight exploration plus audited I/B data; no trained-model claim")
    for stage in ("collect", "evaluate"):
        for profile in ("smoke", "pilot", "full"):
            if profile == "smoke" and stage == "collect":
                continue
            plan(config, stage, profile, 4)
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(destination / "project.tar.gz", "x:gz", compresslevel=1) as stream:
        for name in ("src", "scripts", "tests", "deployment", "benchmarks", "pyproject.toml", "README.md", "LICENSE", DOCUMENT):
            stream.add(ROOT / name, arcname="robotwin2-full50-project/" + name, filter=keep)
    config["project_sha256"] = checksum(destination / "project.tar.gz")
    (destination / "job.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in BOOTSTRAPS:
        shutil.copyfile(ROOT / "scripts" / name, destination / name)
    verify_candidate(destination)
    return config


def verify_candidate(source):
    source = Path(source)
    config = json.loads((source / "job.json").read_text())
    if (config["project_archive"] != str(RELEASE / "project.tar.gz") or config["output_root"] != OUTPUT
            or config.get("project_dir") != "/tmp/robotwin2-full50-project"):
        raise ValueError("Unexpected release/output scope")
    if checksum(source / "project.tar.gz") != config["project_sha256"] or set(config["bootstrap_sha256"]) != set(BOOTSTRAPS):
        raise ValueError("Candidate digest mismatch")
    with tarfile.open(source / "project.tar.gz") as stream:
        for member in stream.getmembers():
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "robotwin2-full50-project" or member.issym() or member.islnk():
                raise ValueError("Unsafe archive member")
        for name in BOOTSTRAPS:
            if checksum(source / name) != config["bootstrap_sha256"][name]:
                raise ValueError("Bootstrap hash mismatch")
            if stream.extractfile("robotwin2-full50-project/scripts/" + name).read() != (source / name).read_bytes():
                raise ValueError("Source/bootstrap mismatch")
        manifest = config["research_manifest"]
        content = stream.extractfile("robotwin2-full50-project/" + manifest["path"]).read()
        if hashlib.sha256(content).hexdigest() != manifest["sha256"]:
            raise ValueError("Manifest digest mismatch")
        if json.loads(content) != config["research_protocol"]:
            raise ValueError("Inline research protocol differs from archived manifest")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    config = prepare(args.prepare) if args.prepare else verify_candidate(args.verify)
    print(json.dumps({"release": str(RELEASE), "project_sha256": config["project_sha256"],
                      "objects": list(ARTIFACTS), "pilot": [plan(config, s, "pilot", 4) for s in ("collect", "evaluate")]}, indent=2))


if __name__ == "__main__":
    main()
