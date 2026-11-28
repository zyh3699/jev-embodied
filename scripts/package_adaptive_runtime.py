"""Package a versioned private candidate for offline DLC restoration.

Does not install packages, modify interpreters, include model weights, or change
the source runtime. CPU import checks are not GPU or model smoke validation.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

from dlc_adaptive import RUNTIME_MARKER, runtime_identity, validate_runtime_members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/phase2-bootstrap"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-id", required=True)
    args = parser.parse_args()
    if str(args.runtime) != "/tmp/phase2-bootstrap" or not args.runtime.is_dir():
        parser.error("The inherited venvs require /tmp/phase2-bootstrap inside a fresh dedicated container")
    if not runtime_identity({"runtime_dir": str(args.runtime), "runtime_id": args.runtime_id}):
        parser.error("Refusing to package an unmarked, incomplete or differently versioned runtime")
    partial = Path(str(args.output) + ".partial")
    if any(path.exists() or path.is_symlink() for path in (args.output, partial, Path(str(args.output) + ".sha256"), Path(str(args.output) + ".json"))):
        parser.error("Refusing to replace an existing archive or incomplete prior package")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    versions = {}
    for name, path in {"runner": "venvs/phase2", "libero": "venvs/libero",
                       "pi05": "openpi/.venv", "gate": "venvs/vlm"}.items():
        interpreter = args.runtime / path / "bin/python"
        command = "import json,sys,importlib.metadata as m; print(json.dumps({'python':sys.version,'packages':{d.metadata['Name']:d.version for d in m.distributions() if d.metadata['Name']}}))"
        versions[name] = json.loads(subprocess.check_output([str(interpreter), "-c", command], text=True))
    entries = ["python", "openpi", "venvs/phase2", "venvs/libero", "venvs/vlm",
               "libero-config", "egl", "models-staging/openpi-runtime", RUNTIME_MARKER,
               "gate-requirements.in", "gate-requirements.lock", "gate-installed.txt", "gate-import-check.json"]
    def keep(member):
        parts = Path(member.name).parts
        if any(part in {"__pycache__", ".git", ".pytest_cache", ".cache", ".ssh", ".aws", ".azure", ".kube"} for part in parts):
            return None
        if Path(member.name).name == ".env" or Path(member.name).name.startswith(".env."):
            return None
        validate_runtime_members([member], args.runtime)
        return member
    with partial.open("xb") as output:
        with gzip.GzipFile(fileobj=output, mode="wb", compresslevel=1) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as tar:
                for entry in entries:
                    source = args.runtime / entry
                    if not source.exists():
                        raise FileNotFoundError(source)
                    print("Packaging " + entry, flush=True)
                    tar.add(source, arcname=args.runtime.name + "/" + entry, filter=keep)
    digest = hashlib.sha256()
    with partial.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    partial.rename(args.output)
    Path(str(args.output) + ".sha256").write_text(digest.hexdigest() + "  " + args.output.name + "\n")
    provenance = {"runtime_root": str(args.runtime), "archive": str(args.output),
                  "runtime_id": args.runtime_id, "gpu_validated": False,
                  "build_identity": json.loads((args.runtime / RUNTIME_MARKER).read_text()),
                  "sha256": digest.hexdigest(), "bytes": args.output.stat().st_size,
                  "package_seconds": time.monotonic() - started, "environments": versions,
                  "models_included": False, "entries": entries}
    Path(str(args.output) + ".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({key: provenance[key] for key in ("archive", "sha256", "bytes", "package_seconds")}), flush=True)


if __name__ == "__main__":
    main()
