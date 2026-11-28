"""Read one completed result archive locally and freeze all JEV-call steps."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embodied_jev.robotwin_checkpoint import REFERENCE_MODE, SCHEMA, file_sha256


def export(source, destination):
    if not str(source).startswith("/mnt/oss/users/zyh/experiments/"):
        raise ValueError("Reference must be this user's experiment")
    if not destination.resolve().is_relative_to(Path("/tmp")):
        raise ValueError("Download/extract only into task-local /tmp")
    destination.mkdir(exist_ok=False)
    for name in ("report.json", "run.json", "status.json"):
        shutil.copyfile(source / name, destination / name)
    report = json.loads((destination / "report.json").read_text())
    status = json.loads((destination / "status.json").read_text())
    run = json.loads((destination / "run.json").read_text())
    if (not report["complete"] or not report["all_gate_requests_valid"] or not status["evaluation_complete"]
            or report["recorded"] != 1500 or len(report["tasks"]) != 50 or report["seeds_per_task"] != 10):
        raise ValueError("Need the complete frozen 50-task/500-scene reference")
    rows = {r["id"]: r for r in report["rows"] if r["mode"] == REFERENCE_MODE}
    if len(rows) != 500:
        raise ValueError("Expected exactly 500 reference JEV episodes")
    meta = json.loads((source / "lane-00/archive.json").read_text())
    if shutil.disk_usage(destination).free < meta["bytes"] + 2 * 1024**3:
        raise ValueError("Insufficient temporary disk for one archived result")
    local = destination / "reference-results.tar.gz"
    digest, copied = hashlib.sha256(), 0
    with (source / "lane-00/results.tar.gz").open("rb") as reader, local.open("xb") as writer:
        for block in iter(lambda: reader.read(8 * 1024**2), b""):
            writer.write(block)
            digest.update(block)
            copied += len(block)
            if copied % (256 * 1024**2) < len(block):
                print(json.dumps({"reference_download_bytes": copied, "total": meta["bytes"]}), flush=True)
    if copied != meta["bytes"] or digest.hexdigest() != meta["sha256"]:
        raise ValueError("Reference archive hash/size mismatch")
    targets = {f"output/evaluation/{identifier}--{REFERENCE_MODE}/result.json": identifier for identifier in rows}
    cases = {}
    with tarfile.open(local, "r|gz") as stream:
        for member in stream:
            if member.name not in targets:
                continue
            if not member.isfile() or member.size > 32 * 1024**2:
                raise ValueError("Unexpected reference audit member")
            identifier = targets[member.name]
            if identifier in cases:
                raise ValueError("Duplicate reference audit")
            audit = json.load(stream.extractfile(member))
            row = rows[identifier]
            steps = [e["step"] for e in audit["events"] if "gate_evidence" in e and "answer" in e]
            if (audit["initial_fingerprint"] != row["initial_fingerprint"] or audit["gate_errors"]
                    or len(steps) != row["gate_calls"] or len(steps) != audit["gate_calls"]):
                raise ValueError("Reference audit/report does not agree: " + identifier)
            cases[identifier] = {**{k: audit["case"][k] for k in ("id", "task", "seed", "prompt", "task_config")},
                                 "expected_initial_fingerprint": audit["initial_fingerprint"],
                                 "checkpoint_steps": steps, "reference_steps": audit["steps"],
                                 "native_step_limit": audit["native_step_limit"]}
            if len(cases) % 50 == 0:
                print(json.dumps({"extracted_checkpoint_cases": len(cases), "total": len(rows)}), flush=True)
            if len(cases) == len(rows):
                break
    if set(cases) != set(rows):
        raise ValueError("Missing reference episode audits")
    manifest = {"schema": SCHEMA, "reference_mode": REFERENCE_MODE, "task_config": "demo_clean",
                "reference_run": str(source), "reference_project_sha256": run["project_sha256"],
                "reference_report_sha256": file_sha256(destination / "report.json"),
                "reference_archive_sha256": digest.hexdigest(),
                "cases": [cases[key] for key in sorted(cases)],
                "checkpoint_count": sum(len(c["checkpoint_steps"]) for c in cases.values()),
                "scope": "Exact observed JEV-call control steps, not newly recomputed eligible-boundary times",
                "after_reference_end": "No extrapolation; use native queue exhaustion only"}
    (destination / "checkpoints.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"exported": str(destination / "checkpoints.json"), "cases": len(cases),
                      "checkpoint_count": manifest["checkpoint_count"],
                      "manifest_sha256": file_sha256(destination / "checkpoints.json")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
