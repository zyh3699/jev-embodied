#!/usr/bin/env python3
"""Prepare 40 historical RoboTwin decision examples without API or GPU calls.

Run inspect before prepare. Only two output objects are written: samples.jsonl
and manifest.json. Original archives are streamed, never extracted to disk.
Images are decoded from MP4 bytes through Linux memfd and re-encoded as JPEG.
The input images are compressed video evidence, not original simulator PNGs.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import tarfile
import time


PERSONAL_ROOT = Path("/mnt/oss/users/zyh")
DEFAULT_ROOT = PERSONAL_ROOT / "experiments/robotwin2-mechanism-v1/full-20261109T030009-3ddceb"
MODE = "jev-check10-k10"
QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)
STATE_FIELDS = frozenset({
    "task", "reference_robot_state", "current_robot_state", "robot_dimension_info",
    "prediction_age_steps", "remaining_steps", "next_actions", "recent_executed_actions",
    "action_contract", "image_layout", "recent_row_fields", "context_format",
    "numeric_precision", "control_step", "queue_empty", "last_solver_steps", "action_horizon",
})
IMAGE_LAYOUT = (
    "Two separate images in order: REFERENCE at the last VLA prediction, then CURRENT. "
    "Each image has three columns: head camera, left wrist camera, right wrist camera. "
    "Images are decoded from archived compressed rollout video, not original camera PNGs."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def emit(value):
    print(dumps(value), flush=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def under(path, root):
    candidate, boundary = Path(path).resolve(), Path(root).resolve()
    require(candidate == boundary or boundary in candidate.parents, "Path is outside the permitted directory")
    return candidate


def load_inventory(root):
    """Read one compact group report, and stat only the 40 expected archives."""
    report_path = root / "report.json"
    require(report_path.is_file(), "Group report.json is required; do not infer scene names by broad scans")
    report = json.loads(report_path.read_text())
    rows = [row for row in report.get("rows", []) if row.get("mode") == MODE]
    require(len(rows) == 40, "Expected exactly 40 scene rows for " + MODE)
    ids = [row["id"] for row in rows]
    require(len(set(ids)) == 40, "Duplicate scene ID in source report")
    tasks = defaultdict(list)
    for row in rows:
        case = row["case"]
        require(case["id"] == row["id"], "Scene ID mismatch")
        require(type(case["seed"]) is int and isinstance(case["task"], str), "Invalid task or seed")
        require(row.get("status") not in {"setup_error", "runtime_error"}, "Source episode has a runtime error")
        tasks[case["task"]].append(row)
    require(len(tasks) == 8 and all(len(v) == 5 for v in tasks.values()), "Expected 8 tasks with 5 scenes each")
    roots = [under(path, root) for path in report.get("checkpoint_roots", [])]
    if not roots:
        roots = [root / lane / "checkpoints" for lane in ("lane-00", "lane-01")]
    require(len(roots) <= 4 and len(set(roots)) == len(roots), "Unexpected checkpoint-root inventory")
    plans = []
    for task_index, task in enumerate(sorted(tasks)):
        ordered = sorted(tasks[task], key=lambda row: (row["case"]["seed"], row["id"]))
        # One development scene per task, plus an additional scene in each of
        # the first two tasks. Splits never depend on outcomes or model labels.
        development_indices = {task_index % 5}
        if task_index < 2:
            development_indices.add((task_index + 1) % 5)
        for rank, row in enumerate(ordered):
            case_id = row["id"]
            require(PurePosixPath(case_id).name == case_id and ".." not in case_id, "Unsafe scene ID")
            matches = [candidate / (case_id + ".tar.gz") for candidate in roots
                       if (candidate / (case_id + ".tar.gz")).is_file()]
            require(len(matches) == 1, "Expected exactly one archive for " + case_id)
            archive = under(matches[0], root)
            plans.append({
                "sample_id": f"sample-{len(plans) + 1:03d}",
                "split": "dev" if rank in development_indices else "holdout",
                "case_id": case_id,
                "task_name": task,
                "seed": row["case"]["seed"],
                "target_progress_quantile": QUANTILES[rank],
                "archive": str(archive),
                "archive_bytes": archive.stat().st_size,
                "report_row": row,
            })
    require(Counter(p["split"] for p in plans) == {"dev": 10, "holdout": 30}, "Unexpected split sizes")
    return report_path, plans


def read_scene(plan):
    prefix = f"{plan['case_id']}--{MODE}"
    wanted = {prefix + "/result.json", prefix + "/rollout.mp4"}
    extracted, inventory = {}, []
    with tarfile.open(plan["archive"], "r|gz") as stream:
        for member in stream:
            name = member.name[2:] if member.name.startswith("./") else member.name
            if len(inventory) < 100:
                inventory.append({"name": name, "bytes": member.size, "is_file": member.isfile()})
            if name not in wanted:
                continue
            require(member.isfile() and name not in extracted, "Invalid or duplicated target archive member")
            require(0 < member.size <= 512 * 1024**2, "Unexpectedly large or empty target member")
            fileobj = stream.extractfile(member)
            require(fileobj is not None, "Unable to read target member")
            data = fileobj.read()
            require(len(data) == member.size, "Truncated archive member")
            extracted[name] = data
            if set(extracted) == wanted:
                break
    require(set(extracted) == wanted, "Archive lacks result.json or rollout.mp4 for " + prefix)
    result_bytes, video_bytes = extracted[prefix + "/result.json"], extracted[prefix + "/rollout.mp4"]
    record = json.loads(result_bytes)
    require(record["id"] == plan["case_id"] and record["mode"] == MODE, "Archived identity mismatch")
    require(record["case"] == plan["report_row"]["case"], "Archived task/prompt differs from group report")
    require(record["steps"] == plan["report_row"]["steps"], "Archived length differs from group report")
    require(record["success"] == plan["report_row"]["success"], "Archived outcome differs from group report")
    require(record.get("status") not in {"setup_error", "runtime_error"}, "Archived episode has a runtime error")
    return record, video_bytes, inventory, {"result_sha256": digest(result_bytes), "video_sha256": digest(video_bytes)}


def vector(value, dimension, name):
    require(isinstance(value, list) and len(value) == dimension, name + " has incorrect dimension")
    require(all(type(x) in (int, float) and math.isfinite(x) for x in value), name + " is not finite numeric data")


def validate_state(record, event):
    state = event["gate_evidence"]
    require(isinstance(state, dict) and set(state) == STATE_FIELDS, "Missing or unexpected evidence fields")
    require(state["task"] == record["case"]["prompt"], "Evidence task differs from recorded prompt")
    require(state["context_format"] == "compact-v2", "Unexpected evidence codec")
    require(state["recent_row_fields"] == ["action", "state_delta"], "Unknown recent-action codec")
    require(state["action_horizon"] == 50, "Unexpected VLA horizon")
    require(state["last_solver_steps"] in (5, 10), "Unknown solver budget")
    for key in ("control_step", "prediction_age_steps", "remaining_steps"):
        require(type(state[key]) is int and state[key] >= 0, "Invalid " + key)
    step, age, remaining = state["control_step"], state["prediction_age_steps"], state["remaining_steps"]
    require(step == event["step"] and age == event["prediction_age"], "Event/evidence time mismatch")
    require(step % 10 == 0 and age % 10 == 0 and 0 < age < 50, "Evidence does not map to video frame grid")
    require(remaining == 50 - age and state["queue_empty"] is False, "Queue metadata is inconsistent")
    require(event.get("queue_empty") is False, "Cannot label an already empty queue")
    require(0 <= step - age < step < record["steps"], "Invalid reference/current frame times")
    vector(state["reference_robot_state"], 14, "reference_robot_state")
    vector(state["current_robot_state"], 14, "current_robot_state")
    require(state["robot_dimension_info"] == record["robot_info"], "Robot dimension metadata differs")
    info = state["robot_dimension_info"]
    require(sum(info["arm_dim"]) + sum(info["ee_dim"]) == 14, "Unexpected robot action dimension")
    require(len(state["next_actions"]) == min(10, remaining), "Unexpected next-action prefix length")
    for action in state["next_actions"]:
        vector(action, 14, "next_actions")
    require(len(state["recent_executed_actions"]) == min(10, age), "Unexpected recent-action prefix length")
    for recent in state["recent_executed_actions"]:
        require(isinstance(recent, list) and len(recent) == 2, "Invalid recent-action row")
        vector(recent[0], 14, "recent action")
        vector(recent[1], 14, "measured state delta")
    # Serialization also rejects any non-finite number in unexamined metadata.
    dumps(state)
    return state


def choose_event(record, quantile):
    require(type(record["steps"]) is int and record["steps"] > 0, "Invalid episode length")
    candidates = []
    for event in record.get("events", []):
        if "gate_evidence" in event and event.get("queue_empty") is False:
            validate_state(record, event)
            candidates.append(event)
    require(candidates, "No nonempty-queue decision state is available")
    target = quantile * record["steps"]
    return min(candidates, key=lambda event: (abs(event["step"] - target), event["step"])), len(candidates)


def decode_images(video_bytes, reference_step, current_step, final_step, quality):
    require(hasattr(os, "memfd_create") and Path("/proc/self/fd").is_dir(), "Linux memfd is required; no disk fallback")
    # These environment settings affect this script only, not the server shell.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "threads;1"
    import cv2
    from PIL import Image
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    indices = {reference_step // 10: "reference", current_step // 10: "current"}
    require(len(indices) == 2, "Reference and current frames must differ")
    expected_count = 1 + final_step // 10 + int(final_step % 10 != 0)
    frames = {}
    fd = os.memfd_create("jev-label-video", flags=getattr(os, "MFD_CLOEXEC", 1))
    with os.fdopen(fd, "w+b") as memory_file:
        memory_file.write(video_bytes)
        memory_file.flush()
        memory_file.seek(0)
        capture = cv2.VideoCapture(f"/proc/self/fd/{fd}")
        try:
            require(capture.isOpened(), "Cannot decode archived MP4 via memfd")
            fps = capture.get(cv2.CAP_PROP_FPS)
            require(abs(fps - 3.0) < 0.01, "Unexpected archival playback FPS")
            reported_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            count = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                require(frame.shape[:2] == (216, 576), "Unexpected camera montage dimensions")
                if count in indices:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    encoded = io.BytesIO()
                    Image.fromarray(rgb).save(encoded, format="JPEG", quality=quality, optimize=False)
                    frames[indices[count]] = encoded.getvalue()
                count += 1
            require(count == expected_count, f"Frame mapping invalid: decoded={count}, expected={expected_count}")
            require(reported_count == count, "MP4 reported and decoded frame counts differ")
        finally:
            capture.release()
    require(set(frames) == {"reference", "current"}, "Missing selected video frame")
    images = []
    for role, step in (("reference", reference_step), ("current", current_step)):
        data = frames[role]
        images.append({"role": role, "control_step": step,
                       "jpeg_base64": base64.b64encode(data).decode("ascii")})
    return images, {"decoded_frame_count": count, "playback_fps": fps,
                    "reference_frame_index": reference_step // 10, "current_frame_index": current_step // 10,
                    "jpeg_bytes": {role: len(data) for role, data in frames.items()},
                    "jpeg_sha256": {role: digest(data) for role, data in frames.items()}}


def inspect(root, plans):
    record, video, members, hashes = read_scene(plans[0])
    event, candidate_count = choose_event(record, plans[0]["target_progress_quantile"])
    state = validate_state(record, event)
    emit({"operation": "inspect", "root": str(root), "mode": MODE,
          "scene_count": len(plans), "split_counts": dict(Counter(p["split"] for p in plans)),
          "archive_inventory": [{k: p[k] for k in ("case_id", "archive", "archive_bytes")} for p in plans],
          "first_archive_members_until_target_files_found_max100": members,
          "first_scene": {"case_id": record["id"], "video_bytes": len(video), "steps": record["steps"],
                          "event_count": len(record["events"]), "candidate_count": candidate_count,
                          "selected_step": event["step"], "reference_step": event["step"] - event["prediction_age"],
                          "state_fields": sorted(state), "robot_state_dimension": len(state["current_robot_state"]),
                          "next_actions": len(state["next_actions"]), "recent_actions": len(state["recent_executed_actions"]),
                          "hashes": hashes},
          "writes": 0, "api_calls": 0})


def prepare(root, output, report_path, plans, quality):
    started = time.monotonic()
    require(not (output / "samples.jsonl").exists() and not (output / "manifest.json").exists(),
            "Refusing to overwrite an existing pilot dataset")
    samples, audit = [], []
    for plan in plans:
        tick = time.monotonic()
        record, video, _, hashes = read_scene(plan)
        event, candidate_count = choose_event(record, plan["target_progress_quantile"])
        state = dict(validate_state(record, event))
        step, reference_step = event["step"], event["step"] - event["prediction_age"]
        images, media = decode_images(video, reference_step, step, record["steps"], quality)
        original_layout = state["image_layout"]
        state["image_layout"] = IMAGE_LAYOUT
        # Only state and images are permitted to enter the model request.
        # sample_id/split are bookkeeping, never model inputs. Audit identity,
        # final outcome, old gate answers, and future frames stay out.
        sample = {"sample_id": plan["sample_id"], "split": plan["split"],
                  "state": state, "images": images}
        samples.append(sample)
        audit.append({k: v for k, v in plan.items() if k != "report_row"} | {
            "mode": MODE, "historical_success": record["success"], "historical_status": record["status"],
            "historical_episode_steps": record["steps"], "selected_step": step, "reference_step": reference_step,
            "candidate_count": candidate_count, "video_bytes": len(video), "media": media,
            "source_hashes": hashes, "original_image_layout": original_layout,
            "model_input_sha256": digest(dumps({"state": state, "images": images}).encode()),
            "preparation_seconds": round(time.monotonic() - tick, 3)})
        emit({"prepared": len(samples), "of": len(plans), "sample_id": plan["sample_id"],
              "step": step, "seconds": audit[-1]["preparation_seconds"]})
    payload = ("\n".join(dumps(sample) for sample in samples) + "\n").encode()
    manifest = {
        "schema": "jev-label-pilot-samples-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root), "source_report": str(report_path), "mode": MODE,
        "sample_count": 40, "split_counts": {"dev": 10, "holdout": 30},
        "tasks": sorted({p["task_name"] for p in plans}), "jpeg_quality": quality,
        "selection": "Within each task, sorted seed rank maps to 20/35/50/65/80 percent of recorded episode length; choose nearest nonempty-queue gate event, lower step wins ties.",
        "selection_uses_historical_length": True,
        "selection_uses_historical_outcome": False,
        "api_input_boundary": "Only samples.jsonl row.state and row.images are sent; sample_id/split and this entire manifest are not model inputs.",
        "visual_evidence": "Archived H.264 MP4 camera montage decoded and JPEG encoded; original full-resolution camera PNGs are not present.",
        "reference_semantics": "At the last VLA prediction, not the previous JEV check.",
        "sampling_caveat": "Offline pilot sampling covers trajectory progress; no counterfactual branches or optimal-decision ground truth are created.",
        "samples_jsonl_bytes": len(payload), "samples_jsonl_sha256": digest(payload),
        "jpeg_bytes_total": sum(sum(item["media"]["jpeg_bytes"].values()) for item in audit),
        "preparation_seconds": round(time.monotonic() - started, 3), "api_calls": 0,
        "audit": audit,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "samples.jsonl").open("xb") as handle:
        handle.write(payload)
    with (output / "manifest.json").open("x") as handle:
        json.dump(manifest, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    emit({"operation": "prepare", "output": str(output), "sample_count": 40,
          "samples_jsonl_bytes": len(payload), "jpeg_bytes_total": manifest["jpeg_bytes_total"],
          "preparation_seconds": manifest["preparation_seconds"], "api_calls": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("inspect", "prepare"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    args = parser.parse_args()
    root = under(args.root, PERSONAL_ROOT)
    require(root.is_dir(), "Source run directory does not exist")
    require(60 <= args.jpeg_quality <= 95, "JPEG quality must be between 60 and 95")
    report_path, plans = load_inventory(root)
    if args.operation == "inspect":
        inspect(root, plans)
    else:
        require(args.output is not None, "prepare requires --output")
        output = under(args.output, PERSONAL_ROOT)
        require(output != root and root not in output.parents, "Output must not be inside the source experiment")
        prepare(root, output, report_path, plans, args.jpeg_quality)


if __name__ == "__main__":
    main()
