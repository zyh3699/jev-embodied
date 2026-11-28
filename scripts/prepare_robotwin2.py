"""Stage pinned RoboTwin evaluation archives, never unpack small files on OSS.

Default is a read-only plan. Network and publication require --execute. All
downloads/range fragments stay in a dedicated /tmp directory; published files
are verified again before their corresponding local temporary file is removed.
No recursive scanning, deletion, global installs, or simulator execution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from prepare_adaptive_assets import download, download_parallel, valid


ROOT = Path(__file__).resolve().parents[1]
MARKER = ".robotwin-preparation.json"


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def targets(lock):
    return [(item, Path(lock["asset_root"] if item["kind"] == "asset" else
                        lock["checkpoint_root"]) / item["name"]) for item in lock["files"]]


def check_paths(lock):
    # These are the destinations explicitly agreed with the user. A typo must
    # not silently become a write into another user's space or global runtime.
    expected = {
        "asset_root": "/mnt/oss/users/zyh/data/robotwin2",
        "checkpoint_root": "/mnt/data/share/checkpoints/pi05-robotwin2",
        "scratch_root": "/tmp/robotwin2-preparation-20261019",
    }
    for key, value in expected.items():
        if lock[key] != value or Path(value).resolve() != Path(value):
            raise ValueError(f"Unexpected or symlinked {key}: {lock[key]}")
    for item in lock["files"]:
        if Path(item["name"]).name != item["name"] or item["kind"] not in ("asset", "checkpoint"):
            raise ValueError("Invalid archive name or kind")
        if len(item["sha256"]) != 64 or item["size"] <= 0:
            raise ValueError("Missing archive identity")


def scratch_identity(lock):
    scratch = Path(lock["scratch_root"])
    identity = {"repository": lock["repository"], "revision": lock["revision"],
                "scratch_root": str(scratch)}
    if scratch.exists():
        marker = scratch / MARKER
        if not marker.is_file() or json.loads(marker.read_text()) != identity:
            raise ValueError("Existing scratch directory is not owned by this preparation; do not delete it")
    else:
        scratch.mkdir()  # Parent /tmp already exists. Never mkdir an arbitrary tree.
        (scratch / MARKER).write_text(json.dumps(identity, indent=2) + "\n")
    return scratch


def publish(source, target, item):
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not valid(target, item):
            raise ValueError(f"Refusing to overwrite an existing different file: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # OSS does not provide POSIX rename/link semantics. Use one sequential
    # object write, then a complete hash check; interrupted objects stay visible
    # as incomplete and are NOT silently accepted or overwritten on a rerun.
    with source.open("rb") as reader, target.open("xb") as writer:
        shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
    if not valid(target, item):
        raise ValueError(f"Published copy failed verification; inspect without overwriting: {target}")


def run(lock, *, endpoint, workers, only=None, verify_only=False):
    check_paths(lock)
    scratch = None if verify_only else scratch_identity(lock)
    results = []
    for item, target in targets(lock):
        if only and item["name"] not in only:
            continue
        if target.is_symlink():
            raise ValueError(f"Refusing symlink target: {target}")
        if target.exists():
            if not valid(target, item):
                raise ValueError(f"Existing destination differs; inspect it before proceeding: {target}")
            emit("verified_existing", name=item["name"], path=str(target))
        elif verify_only:
            raise ValueError(f"Missing pinned archive: {target}")
        else:
            partial = scratch / (item["name"] + ".partial")
            if partial.is_symlink():
                raise ValueError("Refusing symlink partial")
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > item["size"]:
                raise ValueError("Oversize temporary file; inspect before removing")
            # Parallel ranges plus contiguous assembly can temporarily use 2x.
            required = 2 * item["size"] + 2 * 1024**3
            if shutil.disk_usage(scratch).free < required:
                raise ValueError(f"Insufficient local scratch: need {required} free bytes")
            url = (endpoint.rstrip("/") + "/datasets/" + lock["repository"] +
                   "/resolve/" + lock["revision"] + "/" + item["path"] + "?download=true")
            emit("download_start", name=item["name"], size=item["size"],
                 endpoint=endpoint, workers=workers)
            if not valid(partial, item):
                if workers > 1:
                    download_parallel(url, partial, item["size"], workers=workers)
                else:
                    download(url, partial, item["size"])
            if not valid(partial, item):
                raise ValueError(f"Downloaded SHA-256 mismatch: {item['name']}")
            emit("local_verified", name=item["name"])
            publish(partial, target, item)
            # This exact task-owned temporary archive is removed only after
            # the complete persistent copy has passed its size + SHA-256 check.
            partial.unlink()
            emit("published", name=item["name"], path=str(target), sha256=item["sha256"])
        results.append({"name": item["name"], "path": str(target), "size": item["size"],
                        "sha256": item["sha256"], "verified": True})
    report = {"archives_ready": True, "selection_only": bool(only), "files": results,
              "runtime_ready": False, "gpu_render_verified": False,
              "note": "Archives only; no dependencies installed or experiment executed"}
    if not verify_only:
        (scratch / "archives-report.json").write_text(json.dumps(report, indent=2) + "\n")
    emit("complete", **report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "deployment/robotwin2/assets-lock.json")
    parser.add_argument("--endpoint", choices=("https://huggingface.co", "https://hf-mirror.com"),
                        default="https://huggingface.co")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    if args.only and not set(args.only).issubset({f["name"] for f in lock["files"]}):
        parser.error("Unknown --only archive name")
    if not args.execute and not args.verify_only:
        emit("plan", network=False, writes=False,
             total_download_bytes=sum(i["size"] for i, _ in targets(lock)
                                      if not args.only or i["name"] in args.only),
             targets=[str(p) for i, p in targets(lock) if not args.only or i["name"] in args.only],
             scratch=lock["scratch_root"], oss_unpacked=False,
             runtime_ready=False)
        return
    run(lock, endpoint=args.endpoint, workers=args.workers,
        only=args.only, verify_only=args.verify_only)


if __name__ == "__main__":
    main()
