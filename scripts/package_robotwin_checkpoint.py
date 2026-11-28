"""Publish an isolated supplementary checkpoint-replan release; no old writes."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_jev.robotwin_checkpoint import CHECKPOINT_MODE, file_sha256, load_reference_cases
from package_robotwin_dlc import keep, publish

RELEASE = Path("/mnt/oss/users/zyh/releases/jev-robotwin2-checkpoint-replan-20261031-v1")
OUTPUT = "/mnt/oss/users/zyh/experiments/robotwin2-checkpoint-replan-v1"


def prepare(reference, destination):
    if destination.exists():
        raise ValueError("Candidate exists; choose a new task-local directory")
    manifest, report = reference / "checkpoints.json", reference / "report.json"
    info = json.loads(manifest.read_text())
    protocol = json.loads((ROOT / "benchmarks/robotwin2-full50.json").read_text())
    cases = load_reference_cases(manifest, file_sha256(manifest), sorted(protocol["official_step_limits"]), 10)
    if (len(cases) != 500 or info["reference_report_sha256"] != file_sha256(report)
            or info["reference_project_sha256"] != "41d9681ac84c023d0065ce52e22d57947d331c34cb73ea852806bba8f0af83fb"
            or info["reference_archive_sha256"] != "32de0e62a31f93a20f453f98937ba68feb03b4cb90d685d00bf576a977a84cdd"
            or info["checkpoint_count"] != 1760):
        raise ValueError("Not the complete pinned 500-scene reference")
    destination.mkdir()
    archive = destination / "project.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as stream:
        for name in ("src", "scripts", "deployment", "benchmarks", "tests", "pyproject.toml", "README.md", "LICENSE",
                     "docs/ROBOTWIN2_CHECKPOINT_REPLAN_DLC.md"):
            stream.add(ROOT / name, arcname="robotwin2-full50-project/" + name, filter=keep)
        for name in ("checkpoints.json", "report.json"):
            stream.add(reference / name, arcname="robotwin2-full50-project/reference/" + name, filter=keep)
    base = json.loads((ROOT / "docs/results/robotwin2-full50-preparation-20261021/dlc-job.json").read_text())
    protocol.update(protocol="robotwin2-frozen-jev-checkpoint-replan-v1", modes=[CHECKPOINT_MODE])
    config = {**base, "project_archive": str(RELEASE / "project.tar.gz"), "project_sha256": file_sha256(archive),
              "output_root": OUTPUT, "full_protocol": protocol,
              "checkpoint_reference": {"run": info["reference_run"], "manifest": "reference/checkpoints.json",
                    "manifest_sha256": file_sha256(manifest), "report": "reference/report.json",
                    "report_sha256": file_sha256(report), "checkpoint_count": info["checkpoint_count"]}}
    (destination / "job.json").write_text(json.dumps(config, indent=2))
    for name in ("dlc_robotwin.py", "dlc_robotwin_scale.py"):
        shutil.copyfile(ROOT / "scripts" / name, destination / name)
    print(json.dumps({"candidate": str(destination), "release": str(RELEASE), "project_sha256": config["project_sha256"],
                      "manifest_sha256": file_sha256(manifest), "planned_episodes": 500, "reference_checkpoints": 1760}, indent=2))


def publish_candidate(source):
    config = json.loads((source / "job.json").read_text())
    if (config["project_archive"] != str(RELEASE / "project.tar.gz")
            or config["output_root"] != OUTPUT or file_sha256(source / "project.tar.gz") != config["project_sha256"]):
        raise ValueError("Candidate identity mismatch")
    if RELEASE.exists():
        raise ValueError("Existing release is immutable")
    for name in ("base", "sim"):
        if Path(config[name + "_archive"] + ".sha256").read_text().split()[0] != config[name + "_sha256"]:
            raise ValueError("Runtime identity mismatch")
    with tarfile.open(source / "project.tar.gz") as stream:
        for name in ("dlc_robotwin.py", "dlc_robotwin_scale.py"):
            if stream.extractfile("robotwin2-full50-project/scripts/" + name).read() != (source / name).read_bytes():
                raise ValueError("Bootstrap/source mismatch")
    RELEASE.mkdir()
    for name in ("project.tar.gz", "job.json", "dlc_robotwin.py", "dlc_robotwin_scale.py"):
        publish(source / name, RELEASE / name)
    print(json.dumps({"published": str(RELEASE), "project_sha256": config["project_sha256"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path)
    action.add_argument("--publish", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if not args.reference:
            parser.error("--prepare needs --reference")
        prepare(args.reference, args.prepare)
    else:
        publish_candidate(args.publish)
