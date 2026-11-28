"""Collect a bounded RoboTwin report bundle and build a standalone HTML.

Collection reads two result files from this user's OSS and writes ONE archive
under /tmp. It never extracts assets or a directory tree onto OSS.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import statistics
import tarfile


JOB = "development-20261019T082022-1727da"
RESULTS = Path("/mnt/oss/users/zyh/experiments/robotwin2-adaptive-v1") / JOB
MODES = ("pi05-native", "pi05-short", "pi05-decider-compact", "pi05-decider-sparse")
CASES = ("handover_block-11", "put_bottles_dustbin-9")
MEDIA_MODES = ("pi05-native", "pi05-decider-sparse")
FIELDS = ("id", "mode", "success", "status", "steps", "rollout_seconds", "vla_calls", "gate_calls")


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def summarize(report, archive):
    rows = report["rows"]
    if len(rows) != 120 or report.get("complete") is not True or report.get("all_gate_requests_valid") is not True:
        raise ValueError("This report requires the completed 120-episode development evaluation")
    if archive["exit_status"] != 0 or archive["debug_existing_base"]:
        raise ValueError("Expected a successful actual DLC run")
    by = {(r["id"], r["mode"]): r for r in rows}
    cases = sorted({r["id"] for r in rows})
    for case in cases:
        if len({by[case, mode]["initial_fingerprint"] for mode in MODES}) != 1:
            raise ValueError("Paired input mismatch")
    modes = []
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        requests = {key: [x for r in group for x in r[key]] for key in ("vla_seconds", "gate_seconds")}
        modes.append({"id": mode, "n": len(group), "successes": sum(r["success"] is True for r in group),
                      "rollout_seconds": mean(r["rollout_seconds"] for r in group),
                      "steps": mean(r["steps"] for r in group),
                      "vla_calls": sum(r["vla_calls"] for r in group),
                      "gate_calls": sum(r["gate_calls"] for r in group),
                      "gate_errors": sum(len(r["gate_errors"]) for r in group),
                      "request_seconds": {key: mean(values) for key, values in requests.items()},
                      "statuses": dict(Counter(r["status"] for r in group))})
    pairs = [(by[case, "pi05-native"], by[case, "pi05-decider-sparse"]) for case in cases]
    both = [(a, b) for a, b in pairs if a["success"] and b["success"]]
    task_success = []
    for task in sorted({r["case"]["task"] for r in rows}):
        task_success.append({"task": task, "modes": {
            mode: {"n": len(group := [r for r in rows if r["case"]["task"] == task and r["mode"] == mode]),
                   "successes": sum(r["success"] is True for r in group)} for mode in MODES}})
    case_rows = []
    for case in CASES:
        selected = {mode: {key: by[case, mode][key] for key in FIELDS} for mode in MEDIA_MODES}
        selected["id"] = case
        selected["task"] = by[case, "pi05-native"]["case"]["task"]
        selected["replan_steps"] = [e["step"] for e in by[case, "pi05-decider-sparse"]["events"] if e["reason"] == "gate_replan"]
        case_rows.append(selected)
    return {"schema": "robotwin2-presentation-v1", "job": JOB, "source": str(RESULTS),
            "archive": archive, "episodes": len(rows), "tasks": 6, "seeds_per_task": 5,
            "model": "pi05-robotwin2 / 29999", "gate_model": "Mapika/decider-2b-vision",
            "modes": modes, "task_success": task_success, "cases": case_rows,
            "paired": {"both_success_n": len(both),
                       "native_seconds": mean(a["rollout_seconds"] for a, b in both),
                       "sparse_seconds": mean(b["rollout_seconds"] for a, b in both),
                       "success_gain": [b["id"] for a, b in pairs if b["success"] and not a["success"]],
                       "success_loss": [b["id"] for a, b in pairs if a["success"] and not b["success"]]},
            "notes": ["Same frozen cotrained VLA; not unseen-task VLA generalization",
                      "GIFs sample every ten control actions; playback is not wall-clock timing",
                      "Gate scores and sparse schedule are experimental controls, not safety guarantees"]}


def add_bytes(stream, name, value):
    member = tarfile.TarInfo(name)
    member.size = len(value)
    member.mode = 0o644
    stream.addfile(member, io.BytesIO(value))


def collect(output):
    if output.parent != Path("/tmp") or output.exists() or not output.name.startswith("robotwin2-html-evidence-"):
        raise ValueError("Use a new task-specific /tmp/robotwin2-html-evidence-*.tar.gz")
    archive = json.loads((RESULTS / "archive.json").read_text())
    report = json.loads((RESULTS / "report.json").read_text())
    evidence = summarize(report, archive)
    del report
    print("Reading one result archive sequentially into memory; no OSS extraction", flush=True)
    data = (RESULTS / "results.tar.gz").read_bytes()
    if hashlib.sha256(data).hexdigest() != archive["sha256"]:
        raise ValueError("Results archive checksum mismatch")
    wanted = {f"output/evaluation/{case}--{mode}/rollout.gif": f"media/{case}--{mode}.gif"
              for case in CASES for mode in MEDIA_MODES}
    selected = {}
    total_gifs = total_mp4s = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as source:
        for member in source:
            if not member.isfile():
                continue
            total_gifs += member.name.endswith("/rollout.gif")
            total_mp4s += member.name.endswith("/rollout.mp4")
            if member.name in wanted:
                value = source.extractfile(member).read()
                if not value.startswith((b"GIF87a", b"GIF89a")):
                    raise ValueError("Invalid source GIF")
                selected[wanted[member.name]] = value
            elif member.name in ("output/driver.json", "output/restore-timing.json", "output/startup.json"):
                evidence[member.name.split("/")[-1].replace(".json", "")] = json.load(source.extractfile(member))
    if len(selected) != 4 or total_gifs != 120 or total_mp4s != 120:
        raise ValueError("Missing required media")
    evidence["media_counts"] = {"gif": total_gifs, "mp4": total_mp4s}
    with output.open("xb") as target, tarfile.open(fileobj=target, mode="w:gz", compresslevel=1) as bundle:
        add_bytes(bundle, "evidence.json", json.dumps(evidence, ensure_ascii=False, indent=2).encode())
        for name, value in selected.items():
            add_bytes(bundle, name, value)
    print(json.dumps({"bundle": str(output), "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                      "selected_gifs": {name: len(value) for name, value in selected.items()}}), flush=True)


def build(bundle, output, *, replace=False):
    root = Path(__file__).resolve().parents[1]
    template = (root / "docs/templates/robotwin2-report.html").read_text()
    with tarfile.open(bundle) as source:
        evidence = json.load(source.extractfile("evidence.json"))
        template = template.replace("{{REPORT_JSON}}", json.dumps(evidence, ensure_ascii=False).replace("<", "\\u003c"))
        for case in CASES:
            for mode in MEDIA_MODES:
                name = f"media/{case}--{mode}.gif"
                encoded = base64.b64encode(source.extractfile(name).read()).decode()
                template = template.replace("{{" + case + "--" + mode + "}}", "data:image/gif;base64," + encoded)
    if "{{" in template:
        raise ValueError("Unfilled template field")
    if output.exists() and not replace:
        raise ValueError("Refusing to overwrite an existing HTML; choose a new file")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template)
    print(json.dumps({"html": str(output.resolve()), "bytes": output.stat().st_size,
                      "standalone": True, "gif_count": 4}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--output", type=Path, required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--bundle", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument("--replace", action="store_true", help="Replace the explicitly selected generated HTML")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.output)
    else:
        build(args.bundle, args.output, replace=args.replace)


if __name__ == "__main__":
    main()
