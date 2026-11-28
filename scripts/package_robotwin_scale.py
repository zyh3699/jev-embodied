"""Freeze/publish the full-50 RoboTwin evaluation without changing old releases."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile

from package_robotwin_dlc import checksum, keep, publish

ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path("/mnt/oss/users/zyh/releases/jev-robotwin2-full50-20261021-v1")


def prepare(destination):
    if destination.exists():
        raise ValueError("Existing candidate directory; use a new explicit path")
    destination.mkdir()
    archive = destination / "project.tar.gz"
    names = ("src", "scripts", "deployment", "benchmarks", "tests", "pyproject.toml", "README.md", "LICENSE",
             "docs/ROBOTWIN2_FULL50_DLC.md")
    with tarfile.open(archive, "w:gz", compresslevel=1) as stream:
        for name in names:
            stream.add(ROOT / name, arcname="robotwin2-full50-project/" + name, filter=keep)
    base = json.loads((ROOT / "docs/results/robotwin2-preparation-20261019/dlc-job.json").read_text())
    protocol = json.loads((ROOT / "benchmarks/robotwin2-full50.json").read_text())
    config = {**base, "project_archive": str(RELEASE / "project.tar.gz"), "project_sha256": checksum(archive),
              "project_dir": "/tmp/robotwin2-full50-project", "full_protocol": protocol,
              "output_root": "/mnt/oss/users/zyh/experiments/robotwin2-full50-v1"}
    config.pop("profiles", None)
    (destination / "job.json").write_text(json.dumps(config, indent=2))
    for name in ("dlc_robotwin_scale.py", "dlc_robotwin.py"):
        shutil.copyfile(ROOT / "scripts" / name, destination / name)
    print(json.dumps({"candidate": str(destination), "project_sha256": config["project_sha256"],
                      "project_bytes": archive.stat().st_size, "planned_clean_episodes": 1500}, indent=2))


def publish_candidate(source):
    config = json.loads((source / "job.json").read_text())
    if config["project_archive"] != str(RELEASE / "project.tar.gz") or checksum(source / "project.tar.gz") != config["project_sha256"]:
        raise ValueError("Candidate identity mismatch")
    if RELEASE.exists():
        raise ValueError("Published release exists; never overwrite")
    for key in ("base", "sim"):
        if Path(config[f"{key}_archive"] + ".sha256").read_text().split()[0] != config[f"{key}_sha256"]:
            raise ValueError("Pinned runtime sidecar mismatch")
    # Check bootstrap copies against the source that the project hash freezes.
    with tarfile.open(source / "project.tar.gz") as stream:
        for name in ("dlc_robotwin_scale.py", "dlc_robotwin.py"):
            if stream.extractfile("robotwin2-full50-project/scripts/" + name).read() != (source / name).read_bytes():
                raise ValueError("Bootstrap differs from frozen source")
    RELEASE.mkdir()
    for name in ("project.tar.gz", "job.json", "dlc_robotwin_scale.py", "dlc_robotwin.py"):
        publish(source / name, RELEASE / name)
    print(json.dumps({"published": str(RELEASE), "project_sha256": config["project_sha256"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, help="Build a new local candidate directory")
    action.add_argument("--publish", type=Path, help="Publish candidate into this user's immutable OSS release")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        publish_candidate(args.publish)


if __name__ == "__main__":
    main()
