"""Publish a frozen offline runtime/code package into this user's OSS release."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from dlc_adaptive import validate_runtime_members

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path("/tmp/robotwin2-runtime")
RELEASE = Path("/mnt/oss/users/zyh/releases/jev-robotwin2-dlc-20261019-v1")


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


def publish(source, target):
    if target.exists():
        raise ValueError("Refusing to overwrite published artifact: " + str(target))
    with source.open("rb") as reader, target.open("xb") as writer:
        shutil.copyfileobj(reader, writer, 8 * 1024**2)
    digest = checksum(source)
    if checksum(target) != digest:
        raise ValueError("Uploaded artifact hash mismatch")
    return digest


def keep(member):
    parts = Path(member.name).parts
    if any(p in {"__pycache__", ".git", ".cache", ".pytest_cache", ".aws", ".ssh"}
           or p.startswith(("._", ".env")) for p in parts):
        return None
    return member


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("runtime", "project"), required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not args.execute:
        print(json.dumps({"writes": False, "phase": args.phase, "release": str(RELEASE)}))
        return
    if args.phase == "runtime":
        identity = json.loads((RUNTIME / "build-state.json").read_text())
        if identity.get("build_complete") is not True or identity["runtime_root"] != str(RUNTIME):
            raise ValueError("Incomplete or unmarked runtime")
        archive = Path("/tmp/robotwin2-sim-cu121-20261019-v1.tar.gz")
        if archive.exists():
            raise ValueError("Existing temporary runtime archive; inspect it, do not overwrite")
        entries = ["python", "sim", "cuda", "graphics", "installed.json", "sim-requirements.lock", "build-state.json",
                   "installer-patches.json", "lbfgs-backend.json", "lbfgs-config-backups"]
        with archive.open("xb") as writer, gzip.GzipFile(fileobj=writer, mode="wb", compresslevel=1) as zipped:
            with tarfile.open(fileobj=zipped, mode="w|") as stream:
                def selected(member):
                    if keep(member) is None:
                        return None
                    validate_runtime_members([member], RUNTIME)
                    return member
                for name in entries:
                    print("Packaging runtime " + name, flush=True)
                    stream.add(RUNTIME / name, arcname=RUNTIME.name + "/" + name, filter=selected)
        destination = Path("/mnt/oss/users/zyh/runtime") / archive.name
        digest = publish(archive, destination)
        record = {"archive": str(destination), "sha256": digest, "bytes": archive.stat().st_size,
                  "runtime_id": identity["runtime_id"], "root": str(RUNTIME), "cuda_architecture": "sm_90",
                  "build_identity": identity, "backend": json.loads((RUNTIME / "lbfgs-backend.json").read_text())}
        Path(str(destination) + ".json").write_text(json.dumps(record, indent=2))
        Path(str(destination) + ".sha256").write_text(digest + "  " + archive.name + "\n")
        archive.unlink()
        print(json.dumps(record, indent=2), flush=True)
    else:
        record_path = Path("/mnt/oss/users/zyh/runtime/robotwin2-sim-cu121-20261019-v1.tar.gz.json")
        runtime = json.loads(record_path.read_text())
        archive = Path("/tmp/robotwin2-project-20261019-v1.tar.gz")
        if archive.exists() or RELEASE.exists():
            raise ValueError("Existing release/temporary project package; do not overwrite")
        with tarfile.open(archive, "w:gz", compresslevel=1) as stream:
            for name in ("src", "scripts", "deployment", "benchmarks", "pyproject.toml", "README.md", "LICENSE",
                         "docs/ROBOTWIN2_DLC.md", "docs/ROBOTWIN2_PREPARATION.md"):
                stream.add(ROOT / name, arcname="robotwin2-project/" + name, filter=keep)
        RELEASE.mkdir()
        digest = publish(archive, RELEASE / "project.tar.gz")
        shutil.copyfile(ROOT / "scripts/dlc_robotwin.py", RELEASE / "dlc_robotwin.py")
        config = {"project_archive": str(RELEASE / "project.tar.gz"), "project_sha256": digest,
                  "sim_archive": runtime["archive"], "sim_sha256": runtime["sha256"], "sim_runtime_id": runtime["runtime_id"],
                  "base_archive": "/mnt/oss/users/zyh/runtime/adaptive-runtime-cu121-20261018-v1.tar.gz",
                  "base_sha256": "675c74029dd13e0f9188a03440a554ed7850b9b0b16c4dad32234a4467d08f59",
                  "pi05_model": "/mnt/data/share/checkpoints/pi05-robotwin2/weights/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999",
                  "gate_model": "/mnt/data/share/checkpoints/Mapika/decider-2b-vision",
                  "gate_source": "/mnt/oss/users/zyh/releases/jev-adaptive-20261016/third_party/decider",
                  "output_root": "/mnt/oss/users/zyh/experiments/robotwin2-adaptive-v1",
                  "pi05_port": 8025, "gate_port": 8026,
                  "profiles": {"smoke": {"tasks": ["open_microwave"], "seeds_per_task": 1, "max_steps": 40, "seed_budget": 5},
                               "development": {"tasks": ["open_microwave", "open_laptop", "handover_block", "lift_pot", "stack_bowls_three", "put_bottles_dustbin"],
                                               "seeds_per_task": 5, "max_steps": 2000, "seed_budget": 20}}}
        (RELEASE / "job.json").write_text(json.dumps(config, indent=2))
        archive.unlink()
        print(json.dumps(config, indent=2), flush=True)


if __name__ == "__main__":
    main()
