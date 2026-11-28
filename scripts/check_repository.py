"""Check the source checkout offline, without importing project code or writing files.

This is a bounded source/configuration check, not a complete secret audit. Runtime
trees, archives, Git history, and large documentation/media are not inspected.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path, PurePosixPath
import re


ROOT = Path(__file__).resolve().parents[1]
CATALOG = "experiments/catalog.json"
REQUIRED_DIRECTORIES = (
    "src/embodied_jev", "scripts", "tests", "frontend", "benchmarks",
    "deployment/adaptive", "deployment/robotwin2", "docs", "experiments",
)
# These paths are used directly by the server, Vite, or source release packagers.
# Moving the enclosing checkout is supported; flattening these paths is not.
REQUIRED_FILES = (
    "pyproject.toml", "package.json", "package-lock.json", "vite.config.js",
    "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", ".env.example",
    "src/embodied_jev/__init__.py", "src/embodied_jev/cli.py",
    "src/embodied_jev/server.py", "src/embodied_jev/physics.py",
    "src/embodied_jev/assets/panda/panda.xml",
    "src/embodied_jev/assets/panda/LICENSE",
    "frontend/index.html", "frontend/main.js",
    "scripts/serve_decider_vision.py", "scripts/render_phase2_comparison.py",
    "deployment/adaptive/model-lock.json",
    "deployment/adaptive/runtime-lock-cu12.json",
    "deployment/robotwin2/assets-lock.json",
    "benchmarks/robotwin2-full50.json", "benchmarks/robotwin2-mechanism-hard8.json",
    "benchmarks/robotwin2-research.json",
    "docs/ROBOTWIN2_DLC.md", "docs/ROBOTWIN2_PREPARATION.md",
    "docs/ROBOTWIN2_FULL50_DLC.md", "docs/ROBOTWIN2_CHECKPOINT_REPLAN_DLC.md",
    "docs/ROBOTWIN2_RESEARCH_DLC.md", "docs/ROBOTWIN2_MECHANISM_DLC.md",
    "docs/results/robotwin2-preparation-20261019/dlc-job.json",
    "docs/results/robotwin2-full50-preparation-20261021/dlc-job.json",
    "docs/results/robotwin2-mechanism-preparation-20261107/task-selection.json",
    CATALOG,
)
CONTROLLED_ROOTS = ("src", "scripts", "tests", "frontend", "benchmarks",
                    "deployment", "experiments", "docs", ".github")
EXCLUDED_DIRECTORIES = frozenset({
    ".git", ".aws", ".ssh", ".azure", ".kube", ".config", ".codex",
    ".agents", ".cache", ".sim", ".pytest_cache", ".env", "__pycache__",
    "node_modules", "runs", "build", "dist", "playwright-results",
    "third_party", "checkpoints", "models", "datasets", "data", "outputs",
    "logs", "runtime", "runtimes",
})
TEXT_SUFFIXES = frozenset({".py", ".json", ".toml", ".md", ".rst", ".txt",
                           ".in", ".yaml", ".yml", ".sh", ".js", ".css", ".html"})
MAX_PARSE_BYTES = 8 * 1024 * 1024
MAX_SCAN_BYTES = 2 * 1024 * 1024
SECRET_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{30,}\b",
    r"\bgithub_pat_[A-Za-z0-9_]{40,}\b",
    r"\bhf_[A-Za-z0-9]{30,}\b",
    r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b",
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
))


def excluded_directory(name):
    return (name in EXCLUDED_DIRECTORIES or name.startswith((".venv", "venv"))
            or name.endswith(".egg-info"))


def repository_path(root, reference):
    """Resolve an explicit repository-relative path without following symlinks."""
    if (not isinstance(reference, str) or not reference or "\\" in reference
            or "\x00" in reference):
        raise ValueError("Expected a nonempty POSIX relative path")
    relative = PurePosixPath(reference)
    if (relative.is_absolute() or any(part in {"", ".", ".."} for part in reference.split("/"))
            or ":" in relative.parts[0]):
        raise ValueError("Absolute, ambiguous, or escaping paths are forbidden")
    if (any(excluded_directory(part) for part in relative.parts[:-1])
            or (relative.name.startswith(".env") and relative.name != ".env.example")):
        raise ValueError("Private or runtime paths are outside this check")
    candidate = root
    for part in relative.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError("Symlink references are forbidden")
    if not candidate.resolve().is_relative_to(root):
        raise ValueError("Path escapes the repository")
    return candidate


def add_error(report, kind, path, message):
    # Messages are fixed descriptions, never source excerpts or parser exceptions.
    report["errors"].append({"kind": kind, "path": path, "message": message})


def load_json(path, relative, report):
    try:
        if path.stat().st_size > MAX_PARSE_BYTES:
            add_error(report, "json", relative, "JSON exceeds the offline parse limit")
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        add_error(report, "json", relative, "Cannot read or parse JSON")
        return None
    report["checked"]["json_files"] += 1
    return value


def validate_catalog(root, catalog, report):
    """Validate catalog structure and return its safe, existing file references."""
    references = set()
    if (not isinstance(catalog, dict) or type(catalog.get("schema_version")) is not int
            or catalog["schema_version"] != 1
            or not isinstance(catalog.get("experiments"), list)):
        add_error(report, "catalog", CATALOG, "Expected schema_version 1 and an experiments list")
        return references
    ids = set()
    for entry in catalog["experiments"]:
        if not isinstance(entry, dict):
            add_error(report, "catalog", CATALOG, "Each experiment must be an object")
            continue
        if not all(isinstance(entry.get(key), str) and entry[key].strip()
                   for key in ("id", "title", "status")):
            add_error(report, "catalog", CATALOG, "Experiment id, title, and status are required strings")
        identifier = entry.get("id")
        if isinstance(identifier, str):
            if identifier in ids:
                add_error(report, "catalog", CATALOG, "Experiment ids must be unique")
            ids.add(identifier)
        for key in ("entrypoints", "configs", "docs"):
            values = entry.get(key)
            if not isinstance(values, list):
                add_error(report, "catalog", CATALOG, "Entrypoints, configs, and docs must be path lists")
                continue
            for value in values:
                try:
                    path = repository_path(root, value)
                except (OSError, ValueError):
                    add_error(report, "catalog_path", CATALOG, "Unsafe or invalid experiment file reference")
                    continue
                if not path.is_file():
                    add_error(report, "catalog_path", value, "Referenced experiment file is missing")
                else:
                    references.add(value)
    report["checked"]["experiments"] = len(catalog["experiments"])
    return references


def controlled_files(root, report):
    """Walk source directories only, without traversing symlinks or runtime trees."""
    paths = set()
    for name in CONTROLLED_ROOTS:
        directory = root / name
        if not directory.is_dir() or directory.is_symlink():
            continue
        for current, directories, files in os.walk(directory, followlinks=False):
            current = Path(current)
            retained = []
            for child in directories:
                candidate = current / child
                relative = candidate.relative_to(root).as_posix()
                if (excluded_directory(child) or relative == "docs/results"
                        or relative == "src/embodied_jev/web"):
                    continue
                if candidate.is_symlink():
                    add_error(report, "unsafe_path", relative, "Source directory symlink is not inspected")
                    continue
                retained.append(child)
            directories[:] = sorted(retained)
            for filename in files:
                candidate = current / filename
                if candidate.suffix not in TEXT_SUFFIXES:
                    continue
                relative = candidate.relative_to(root).as_posix()
                try:
                    repository_path(root, relative)
                except (OSError, ValueError):
                    add_error(report, "unsafe_path", relative, "Source file is outside the allowed path scope")
                    continue
                paths.add(relative)
    return paths


def scan_text(path):
    """Read bounded chunks; return only whether a high-confidence pattern exists."""
    tail = ""
    with path.open(encoding="utf-8") as stream:
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                return False
            text = tail + chunk
            if any(pattern.search(text) for pattern in SECRET_PATTERNS):
                return True
            tail = text[-512:]


def check_repository(root):
    root = Path(root).resolve()
    report = {"ok": False, "checked": {"python_files": 0, "json_files": 0,
                                       "secret_scan_files": 0, "experiments": 0},
              "errors": [], "skipped_large_text": [],
              "scope": "Offline source/config check; excludes runtime trees, archives, media, and Git history"}
    if not root.is_dir():
        add_error(report, "layout", ".", "Repository root is not a directory")
        return report
    for relative in (*REQUIRED_DIRECTORIES, *REQUIRED_FILES):
        try:
            path = repository_path(root, relative)
        except (OSError, ValueError):
            add_error(report, "layout", relative, "Required path is unsafe")
            continue
        present = path.is_dir() if relative in REQUIRED_DIRECTORIES else path.is_file()
        if not present:
            add_error(report, "layout", relative, "Required repository path is missing")
    paths = controlled_files(root, report)
    # Historical result directories are otherwise excluded. Only the exact source
    # release inputs and files explicitly referenced by the catalog are inspected.
    for relative in REQUIRED_FILES:
        try:
            if repository_path(root, relative).is_file():
                paths.add(relative)
        except (OSError, ValueError):
            pass
    try:
        catalog_path = repository_path(root, CATALOG)
        if catalog_path.is_file():
            catalog = load_json(catalog_path, CATALOG, report)
            paths.update(validate_catalog(root, catalog, report))
    except (OSError, ValueError):
        pass  # The required-layout check already reports an unsafe catalog path.
    for relative in sorted(paths):
        path = root / relative
        try:
            size = path.stat().st_size
            if path.suffix == ".py":
                if size > MAX_PARSE_BYTES:
                    add_error(report, "python", relative, "Python source exceeds the offline parse limit")
                else:
                    try:
                        ast.parse(path.read_text(encoding="utf-8"), filename=relative)
                        report["checked"]["python_files"] += 1
                    except (SyntaxError, UnicodeError, ValueError):
                        add_error(report, "python", relative, "Cannot parse Python source")
            elif path.suffix == ".json" and relative != CATALOG:
                load_json(path, relative, report)
            if path.suffix in TEXT_SUFFIXES or relative == ".env.example":
                if size > MAX_SCAN_BYTES:
                    report["skipped_large_text"].append(relative)
                else:
                    try:
                        if scan_text(path):
                            add_error(report, "secret", relative, "Potential credential; inspect this file privately")
                        report["checked"]["secret_scan_files"] += 1
                    except UnicodeError:
                        add_error(report, "text", relative, "Expected UTF-8 source text")
        except OSError:
            add_error(report, "read", relative, "Cannot read source file")
    report["ok"] = not report["errors"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root (default: this script's checkout)")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable result; never source excerpts")
    args = parser.parse_args(argv)
    report = check_repository(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("Repository check: " + ("PASS" if report["ok"] else "FAIL"))
        print(", ".join(f"{key}={value}" for key, value in report["checked"].items()))
        for error in report["errors"]:
            print(f"{error['kind']}: {error['path']}: {error['message']}")
        if report["skipped_large_text"]:
            print("Large text files excluded from secret scan: " + str(len(report["skipped_large_text"])))
        print(report["scope"])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
