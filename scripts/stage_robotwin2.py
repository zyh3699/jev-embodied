"""Restore pinned RoboTwin sources/assets to task-local /tmp, not onto OSS.

This stages files only. It does not install a runtime, load a model, run an
evaluation or claim GPU/render readiness. Default is a read-only presence check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile

from prepare_adaptive_assets import valid


ROOT = Path(__file__).resolve().parents[1]
LOCAL_ROOT = Path("/tmp/robotwin2")
IDENTITY_FILE = ".robotwin-source-identity.json"


def safe_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
        raise ValueError(f"Unsafe archive path: {name!r}")
    return path


def unpack_source(archive, destination, prefix):
    with tarfile.open(archive, "r:gz") as stream:
        members = []
        for member in stream.getmembers():
            name = safe_name(member.name)
            if name.parts[0] != prefix:
                raise ValueError("Unexpected source archive prefix")
            # XPolicyLab ships dozens of unrelated policies, some with absolute
            # symlinks to their authors' local datasets. Do not unpack those
            # policies or follow/relax the archive safety filter for them.
            relative = name.parts[1:]
            if (prefix.startswith("XPolicyLab-") and len(relative) > 1 and
                    relative[0] == "policy" and relative[1] not in ("Pi_05", "__init__.py")):
                continue
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise ValueError("Unexpected special file in source archive")
            # data_filter also checks links, permissions and absolute destinations.
            tarfile.data_filter(member, str(destination))
            members.append(member)
        size = sum(m.size for m in members if m.isfile())
        if shutil.disk_usage(destination).free < size + 1024**3:
            raise ValueError("Insufficient local space for source extraction")
        stream.extractall(destination, members=members, filter="data")


def unpack_asset(archive, destination, expected_root):
    with zipfile.ZipFile(archive) as stream:
        members = []
        names = set()
        for member in stream.infolist():
            name = safe_name(member.filename)
            # Official ZIPs include macOS resource forks; these are not assets.
            if name.parts[0] == "__MACOSX" or name.name == ".DS_Store":
                continue
            if name.parts[0] != expected_root:
                raise ValueError("Unexpected asset archive prefix")
            if member.filename in names:
                raise ValueError("Duplicate ZIP member")
            names.add(member.filename)
            mode = member.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError("Asset ZIP symlink/special files are not allowed")
            members.append(member)
        size = sum(m.file_size for m in members)
        if shutil.disk_usage(destination).free < size + 1024**3:
            raise ValueError("Insufficient local space for asset extraction")
        stream.extractall(destination, members=members)
    return {"entries": len(members), "uncompressed_bytes": size}


def local_copy(source, destination, item):
    if destination.exists():
        if not valid(destination, item):
            raise ValueError(f"Existing local copy differs; inspect without overwriting: {destination}")
        return destination
    if not source.is_file() or source.stat().st_size != item["size"]:
        raise ValueError(f"Missing/incomplete persistent archive: {source}")
    if shutil.disk_usage(destination.parent).free < item["size"] + 1024**3:
        raise ValueError("Insufficient local space for archive copy")
    with source.open("rb") as reader, destination.open("xb") as writer:
        shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
    if not valid(destination, item):
        raise ValueError(f"Local archive hash differs: {destination}")
    return destination


def stage(lock, *, sources_only=False):
    root = LOCAL_ROOT
    if root.resolve() != root or str(root) != "/tmp/robotwin2":
        raise ValueError("Only the agreed task-local /tmp/robotwin2 root is allowed")
    identity = {"sources": lock["sources"], "revision": lock["revision"]}
    identity_file = root / IDENTITY_FILE
    if root.exists() or root.is_symlink():
        if not identity_file.is_file() or json.loads(identity_file.read_text()) != identity:
            raise ValueError("Existing local directory is not this source snapshot; do not delete it")
    else:
        root.mkdir()
        (root / "downloads").mkdir()
        # Completed identity is written only after source extraction succeeds.
        for key, source in lock["sources"].items():
            archive = local_copy(Path(lock["asset_root"]) / "sources" / source["archive"],
                                 root / "downloads" / source["archive"], source)
            repository_name = source["repository"].split("/")[-1]
            prefix = repository_name + "-" + source["revision"]
            unpack_source(archive, root, prefix)
            destination = root / "RoboTwin" if key == "robotwin" else root / "RoboTwin" / "XPolicyLab"
            if destination.exists():
                if key != "xpolicylab" or any(destination.iterdir()):
                    raise ValueError("Existing nonempty source destination")
                destination.rmdir()  # Empty submodule placeholder from this source archive only.
            (root / prefix).rename(destination)
            archive.unlink()  # Exact validated local copy, never the persistent original.
        identity_file.write_text(json.dumps(identity, indent=2) + "\n")
    if not sources_only:
        assets = root / "assets"
        assets.mkdir(exist_ok=True)
        marker = root / ".assets-complete.json"
        asset_identities = [item for item in lock["files"] if item["kind"] == "asset"]
        if marker.exists():
            if json.loads(marker.read_text()) != asset_identities:
                raise ValueError("Different asset identity in existing local tree")
        else:
            # Refuse interrupted extraction, rather than overwriting local files.
            for item in asset_identities:
                expected = Path(item["name"]).stem
                if (assets / expected).exists():
                    raise ValueError("Existing asset tree without completion marker; inspect it first")
            for item in asset_identities:
                archive = local_copy(Path(lock["asset_root"]) / item["name"],
                                     root / "downloads" / item["name"], item)
                expected = Path(item["name"]).stem
                info = unpack_asset(archive, assets, expected)
                target = root / "RoboTwin" / "assets" / expected
                if target.exists() or target.is_symlink():
                    raise ValueError(f"Refusing existing source asset entry: {target}")
                target.symlink_to(assets / expected, target_is_directory=True)
                archive.unlink()
                print(json.dumps({"extracted": item["name"], **info}), flush=True)
            marker.write_text(json.dumps(asset_identities, indent=2) + "\n")
        # The official installer substitutes task-local URDF/CuRobo paths in six
        # small asset templates. All traversed files are under /tmp, not OSS.
        subprocess.run([sys.executable, "scripts/update_embodiment_config_path.py"],
                       cwd=root / "RoboTwin", check=True)
    report = {"sources_staged": True, "assets_staged": not sources_only,
              "asset_paths_configured": not sources_only,
              "workspace": str(root / "RoboTwin"), "assets": str(root / "assets"),
              "runtime_ready": False, "gpu_render_verified": False,
              "checkpoint_extracted": False, "experiment_executed": False}
    (root / "stage-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "deployment/robotwin2/assets-lock.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--sources-only", action="store_true")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    if args.execute:
        report = stage(lock, sources_only=args.sources_only)
    else:
        report = {"check_only": True, "writes": False, "runtime_ready": False,
                  "archives": {item["name"]: (Path(lock["asset_root"] if item["kind"] == "asset" else
                                                    lock["checkpoint_root"]) / item["name"]).is_file()
                               for item in lock["files"]}, "local_root": str(LOCAL_ROOT)}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
