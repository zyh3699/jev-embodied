"""Extract only frozen inference params/assets into the approved CPFS model dir.

Never extract optimizer/train_state, overwrite an existing model tree, install
packages or load a GPU model. Default prints the plan without writes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tarfile

from prepare_adaptive_assets import valid
from stage_robotwin2 import safe_name


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path("/mnt/data/share/checkpoints/pi05-robotwin2")
RUN_NAME = "RoboTwin-lerobot_v30-aloha_agilex-joint-0"
STEP = "29999"


def selected_path(name):
    parts = safe_name(name).parts
    if parts[0] != RUN_NAME:
        raise ValueError("Unexpected checkpoint run prefix")
    if len(parts) >= 3 and parts[1] == STEP and parts[2] in ("params", "assets"):
        return Path(*parts)
    return None


def extract_checkpoint(lock):
    root = Path(lock["checkpoint_root"])
    if root != MODEL_ROOT or root.resolve() != root:
        raise ValueError("Unexpected/symlinked model root")
    items = [i for i in lock["files"] if i["kind"] == "checkpoint"]
    if len(items) != 1:
        raise ValueError("Expected exactly one frozen checkpoint archive")
    item = items[0]
    archive = root / item["name"]
    if not valid(archive, item):
        raise ValueError("Checkpoint archive is missing or failed size/SHA-256 verification")
    destination = root / "weights"
    if destination.exists() or destination.is_symlink():
        raise ValueError("Existing weights directory: inspect it; never overwrite or delete it")
    destination.mkdir()
    files, stats, uncompressed = [], [], 0
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            # Validate names even for skipped training artifacts.
            path = selected_path(member.name)
            if path is None:
                continue
            if not (member.isdir() or member.isfile()):
                raise ValueError("Checkpoint inference tree contains a link/special file")
            target = destination / path
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.size > shutil.disk_usage(destination).free - 1024**3:
                raise ValueError("Insufficient CPFS space for next weight file")
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
            files.append(str(path))
            uncompressed += member.size
            if target.name == "norm_stats.json" and "assets" in path.parts:
                data = json.loads(target.read_text())
                norms = data.get("norm_stats", data)
                stats.append({"path": str(target), "asset_id": target.parent.name,
                              "shapes": {key: {field: len(value) for field, value in fields.items()
                                                if isinstance(value, list)}
                                         for key, fields in norms.items() if isinstance(fields, dict)}})
    model = destination / RUN_NAME / STEP
    if not (model / "params" / "_METADATA").is_file() or not stats:
        raise ValueError("Missing params metadata or checkpoint's own normalization statistics")
    report = {"checkpoint_extracted": True, "model_path": str(model),
              "checkpoint_step": STEP, "archive_sha256": item["sha256"],
              "files": files, "uncompressed_inference_bytes": uncompressed,
              "normalization": stats, "optimizer_extracted": False,
              "model_loaded": False, "runtime_ready": False, "experiment_executed": False}
    (root / "checkpoint-extraction-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "deployment/robotwin2/assets-lock.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    if args.execute:
        report = extract_checkpoint(lock)
    else:
        report = {"writes": False, "model_root": str(MODEL_ROOT), "step": STEP,
                  "extract_only": ["params", "assets"], "runtime_ready": False}
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
