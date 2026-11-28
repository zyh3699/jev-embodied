"""Fetch a frozen Decider snapshot; verify every file before publishing it.

Destination must be explicit. Obtain permission before writing a shared model
directory. An existing identical file is reused; a different file is never replaced.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "sha256" in item:
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest() == item.get("sha256", item.get("git_blob"))


def download(url, partial, size=None):
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "jev-embodied-adaptive/1", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        append = response.status == 206 and offset > 0
        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("Download resume offset mismatch")
        with partial.open("ab" if append else "wb") as stream:
            total = offset if append else 0
            announced = total
            for data in iter(lambda: response.read(4 * 1024 * 1024), b""):
                total += len(data)
                if size is not None and total > size:
                    raise ValueError("Download exceeds pinned size")
                stream.write(data)
                if total - announced >= 128 * 1024 * 1024:
                    print(json.dumps({"downloaded_bytes": total, "expected_bytes": size}), flush=True)
                    announced = total


def download_parallel(url, partial, size, workers=8):
    """Resume a contiguous prefix, then fill verified HTTP ranges concurrently."""
    start = partial.stat().st_size if partial.exists() else 0
    if start >= size:
        return
    chunk_size = 32 * 1024 * 1024
    chunks = [(offset, min(offset + chunk_size, size) - 1) for offset in range(start, size, chunk_size)]
    parts = partial.parent / (partial.name + ".ranges")
    parts.mkdir(exist_ok=True)
    def fetch(bounds):
        begin, end = bounds
        target = parts / f"{begin}-{end}"
        if target.is_file() and target.stat().st_size == end - begin + 1:
            return target
        for attempt in range(3):
            try:
                request = Request(url,
                    headers={"Range": f"bytes={begin}-{end}", "User-Agent": "jev-adaptive/1"})
                with urlopen(request, timeout=90) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {begin}-{end}/{size}":
                        raise ValueError("Server did not honor the requested range")
                    with target.open("wb") as stream:
                        shutil.copyfileobj(response, stream, 1024 * 1024)
                if target.stat().st_size != end - begin + 1:
                    raise ValueError("Incomplete range")
                return target
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
    completed = start
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in chunks]
        for future in as_completed(futures):
            completed += future.result().stat().st_size
            print(json.dumps({"downloaded_bytes": completed, "expected_bytes": size}), flush=True)
    with partial.open("ab") as stream:
        for begin, end in chunks:
            part = parts / f"{begin}-{end}"
            with part.open("rb") as source:
                shutil.copyfileobj(source, stream, 4 * 1024 * 1024)
    # Overall file hash is checked by the caller before publication.
    for part in parts.iterdir():
        part.unlink()
    parts.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dest", required=True, type=Path)
    parser.add_argument("--code-dest", required=True, type=Path)
    parser.add_argument("--staging-dir", required=True, type=Path)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--url-map", type=Path, help="Private temporary map of normal HF redirect URLs / small inline files")
    args = parser.parse_args()
    lock = json.loads((ROOT / "deployment/adaptive/model-lock.json").read_text())
    url_map = json.loads(args.url_map.read_text()) if args.url_map else {}
    if not args.verify_only:
        args.staging_dir.mkdir(parents=True, exist_ok=True)
    for item in lock["files"]:
        target = args.model_dest / item["path"]
        if valid(target, item):
            print("verified " + item["path"], flush=True)
            continue
        if target.exists():
            raise ValueError(f"Refusing to overwrite a different existing model file: {target}")
        if args.verify_only:
            raise ValueError(f"Missing model file: {target}")
        partial = args.staging_dir / (item["path"].replace("/", "_") + ".partial")
        if not valid(partial, item):
            entry = url_map.get(item["path"], {})
            url = entry.get("url") or f"{args.endpoint.rstrip('/')}/{lock['model_id']}/resolve/{lock['revision']}/{item['path']}"
            for attempt in range(3):
                try:
                    if "inline_base64" in entry:
                        partial.write_bytes(base64.b64decode(entry["inline_base64"], validate=True))
                    elif args.parallel and item["size"] > 1024 * 1024 * 1024:
                        download_parallel(url, partial, item["size"])
                    else:
                        download(url, partial, item["size"])
                    if not valid(partial, item):
                        raise ValueError("Downloaded hash mismatch: " + item["path"])
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Copy then publish in the destination filesystem; never move across OSS/CPFS mounts.
        pending = target.with_suffix(target.suffix + ".verified-copy")
        if pending.exists():
            raise ValueError(f"Incomplete prior publication requires inspection: {pending}")
        shutil.copyfile(partial, pending)
        if not valid(pending, item):
            raise ValueError("Destination copy hash mismatch")
        pending.rename(target)
        partial.unlink()
        print("published " + item["path"], flush=True)
    source_revision = args.code_dest / ".source-revision"
    if args.code_dest.exists():
        if not source_revision.is_file() or source_revision.read_text().strip() != lock["code_revision"]:
            raise ValueError("Existing code directory is not the pinned Decider revision")
    elif args.verify_only:
        raise ValueError("Pinned Decider source is missing")
    else:
        archive = args.staging_dir / "decider-source.tar.gz"
        download(f"https://codeload.github.com/{lock['code_repository']}/tar.gz/{lock['code_revision']}", archive)
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            prefix = members[0].name.split("/")[0]
            for member in members:
                candidate = (args.staging_dir / member.name).resolve()
                candidate.relative_to(args.staging_dir.resolve())
                if member.issym() or member.islnk():
                    raise ValueError("Unexpected archive symlink")
            tar.extractall(args.staging_dir, filter="data")
        args.code_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(args.staging_dir / prefix), str(args.code_dest))
        source_revision.write_text(lock["code_revision"] + "\n")
    if not args.verify_only:
        (args.model_dest / "experiment-model-lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"ready": True, "model": str(args.model_dest), "code": str(args.code_dest),
                      "revision": lock["revision"]}), flush=True)


if __name__ == "__main__":
    main()
