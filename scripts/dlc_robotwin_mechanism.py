"""Task-parallel hard-eight mechanism evaluation; --plan is stdlib/read-only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

EVALUATION_MODULE = "embodied_jev.robotwin_mechanism_compare"
BOOTSTRAPS = ("dlc_robotwin.py", "dlc_robotwin_mechanism.py")


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def profile_settings(config, profile, selected_tasks=None):
    if profile not in {"full", "smoke"}:
        raise ValueError("Expected full or smoke profile")
    protocol = config["mechanism_protocol"]
    catalogue, limits = protocol["tasks"], protocol["official_step_limits"]
    if (not catalogue or len(set(catalogue)) != len(catalogue) or
            any(not re.fullmatch(r"[a-z][a-z0-9_]{0,70}", t) for t in catalogue) or
            any(type(limits.get(t)) is not int or limits[t] <= 0 for t in catalogue)):
        raise ValueError("Expected unique safe tasks and positive official limits")
    tasks = list(catalogue if selected_tasks is None else selected_tasks)
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(catalogue):
        raise ValueError("Unknown, duplicate, or empty task subset")
    # Packagers derive this list from MODE_SPECS. Planning never imports a runner.
    modes = list(config.get("modes", protocol.get("modes", [])))
    if (len(modes) != 8 or len(set(modes)) != 8 or "pi05-native" not in modes or
            any(not re.fullmatch(r"[a-z][a-z0-9-]{0,80}", m) for m in modes)):
        raise ValueError("Job configuration must contain eight unique mechanism modes")
    seed_start, count, budget = (protocol[k] for k in ("seed_start", "seeds_per_task", "seed_budget"))
    if (type(seed_start) is not int or seed_start < 2000 or type(count) is not int or count != 5 or
            type(budget) is not int or budget < count):
        raise ValueError("Expected five new expert-feasible seeds per task")
    return {"tasks": tasks, "modes": modes, "seed_start": seed_start,
            "seeds_per_task": 1 if profile == "smoke" else count, "seed_budget": budget,
            "max_steps": 60 if profile == "smoke" else 0,
            "task_config": "demo_clean", "stable_case_order": True, "compact_report": True,
            "continue_preparation_errors": False, "continue_runtime_errors": profile == "full",
            "continue_threshold": protocol.get("continue_threshold", .55),
            "evidence_threshold": protocol.get("evidence_threshold", .65),
            "require_gate_success": True}


def _stdlib_shards(tasks, count, limits):
    """Same deterministic LPT rule as robotwin_scale.shard_tasks, sans imports."""
    if type(count) is not int or not 1 <= count <= len(tasks):
        raise ValueError("GPU count must be between one and the selected task count")
    shards, loads = [[] for _ in range(count)], [0] * count
    for task in sorted(tasks, key=lambda t: (-limits[t], t)):
        index = min(range(count), key=lambda i: (loads[i], i))
        shards[index].append(task)
        loads[index] += limits[task]
    return shards


def plan(config, profile, gpus, selected_tasks=None):
    settings = profile_settings(config, profile, selected_tasks)
    if type(gpus) is not int or not 1 <= gpus <= len(settings["tasks"]):
        raise ValueError("GPU count exceeds selected task count")
    if profile == "smoke":
        settings["tasks"] = settings["tasks"][:gpus]
    catalogue = config["mechanism_protocol"]["tasks"]
    return {"profile": profile, "gpu_lanes": gpus, "settings": settings,
            "shards": _stdlib_shards(settings["tasks"], gpus, config["mechanism_protocol"]["official_step_limits"]),
            "planned_scenes": len(settings["tasks"]) * settings["seeds_per_task"],
            "planned_episodes": len(settings["tasks"]) * settings["seeds_per_task"] * len(settings["modes"]),
            "requested_scope": ("smoke-task-subset" if profile == "smoke" else
                                "hard8-native-selected" if settings["tasks"] == catalogue else "explicit-task-subset"),
            "pairing": "All eight arms share each expert-feasible scene, prompt, and initial fingerprint in one GPU lane",
            "scope_note": "Exploratory native-selected difficult-task subset, not the full 50-task catalogue"}


def lane_config(config, settings_plan, index, device, destination, scratch):
    lane = f"lane-{index:02d}"
    checkpoint_root = str(Path(destination) / lane / "checkpoints")
    settings = {**settings_plan["settings"], "tasks": settings_plan["shards"][index],
                "mechanism_checkpoint_root": checkpoint_root}
    return {**config, "evaluation_module": EVALUATION_MODULE,
            "profiles": {settings_plan["profile"]: settings}, "output_root": str(destination),
            "result_id": lane, "local_scratch_dir": str(Path(scratch) / lane),
            "mechanism_checkpoint_root": checkpoint_root,
            "pi05_port": 8125 + 4 * index, "gate_port": 8126 + 4 * index,
            "lane": {"index": index, "device": device, "tasks": settings["tasks"]}}


def lane_environment(device):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": device["uuid"], "ROBOTWIN_RENDER_DEVICE": "cuda:0",
            "ROBOTWIN_EXPECTED_PCI_BUS_ID": device["pci_bus_id"],
            "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}


@contextmanager
def heartbeat(phase, interval=30):
    stopped = threading.Event()
    started = time.perf_counter()
    def report():
        while not stopped.wait(interval):
            print(json.dumps({"phase": phase, "elapsed_seconds": round(time.perf_counter() - started, 1)}), flush=True)
    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(timeout=1)


def verify_bootstraps(config, folder):
    hashes = config.get("bootstrap_sha256", {})
    if set(hashes) != set(BOOTSTRAPS):
        raise ValueError("Missing pinned bootstrap hashes")
    for name in BOOTSTRAPS:
        if checksum(Path(folder) / name) != hashes[name]:
            raise ValueError("Bootstrap hash mismatch: " + name)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def aggregate_in_runtime(project, reports, tasks, modes, seeds_per_task):
    """The bootstrap Python need not have httpx or runner dependencies installed."""
    code = ("import json,sys; from embodied_jev.robotwin_mechanism_compare import aggregate_reports; "
            "x=json.load(sys.stdin); print(json.dumps(aggregate_reports(*x),allow_nan=False))")
    result = subprocess.run(["/tmp/phase2-bootstrap/venvs/phase2/bin/python", "-c", code],
                            input=json.dumps([reports, tasks, modes, seeds_per_task], allow_nan=False),
                            capture_output=True, text=True, timeout=300, check=True,
                            env={**os.environ, "PYTHONPATH": str(Path(project) / "src"),
                                 "PYTHONDONTWRITEBYTECODE": "1"})
    return json.loads(result.stdout)


def finish_group(destination, scratch, configs, settings_plan, statuses, aggregate, *,
                 primary_error=None, cleanup_errors=(), total_seconds=0, gpu_check_only=False):
    """Best-effort preservation; upload/aggregation errors never replace a cause."""
    destination, scratch = Path(destination), Path(scratch)
    reports, errors = [], list(cleanup_errors)
    for index, child_config in enumerate(configs):
        local = Path(child_config["local_scratch_dir"]) / "output/evaluation/report.json"
        if local.is_file():
            try:
                report = json.loads(local.read_text())
                for row in report.get("rows", []):
                    row.update(lane=index, audit_archive=f"lane-{index:02d}/results.tar.gz")
                reports.append(report)
            except Exception as exc:
                errors.append(f"lane-{index:02d} report: {type(exc).__name__}: {exc}")
        source_log = scratch / f"lane-{index:02d}-launcher.log"
        if source_log.is_file():
            try:
                shutil.copyfile(source_log, destination / source_log.name)
            except Exception as exc:
                errors.append(f"lane-{index:02d} log save: {type(exc).__name__}: {exc}")
    report = None
    if not gpu_check_only:
        try:
            settings = settings_plan["settings"]
            report = aggregate(reports, settings["tasks"], settings["modes"], settings["seeds_per_task"])
            report.update(profile=settings_plan["profile"], task_config=settings["task_config"],
                          requested_scope=settings_plan["requested_scope"],
                          scope_note=settings_plan["scope_note"],
                          checkpoint_roots=[c["mechanism_checkpoint_root"] for c in configs])
        except Exception as exc:
            errors.append(f"aggregate: {type(exc).__name__}: {exc}")
            report = {"protocol": settings_plan.get("protocol", "robotwin2-mechanism-hard8-clean-v1"), "complete": False,
                      "planned": settings_plan["planned_episodes"],
                      "recorded": sum(len(r.get("rows", [])) for r in reports),
                      "requested_scope": settings_plan["requested_scope"], "aggregation_error": errors[-1]}
        try:
            _write_json(destination / "report.json", report)
        except Exception as exc:
            errors.append(f"group report save: {type(exc).__name__}: {exc}")
    all_lanes_ok = len(statuses) == settings_plan["gpu_lanes"] and all(s == 0 for s in statuses)
    complete = gpu_check_only or bool(report and report.get("complete"))
    cause = f"{type(primary_error).__name__}: {primary_error}" if primary_error else None
    state = {"lane_exit_statuses": statuses, "all_lanes_ok": all_lanes_ok,
             "evaluation_complete": None if gpu_check_only else complete,
             "gpu_check_only": gpu_check_only, "total_job_seconds": total_seconds,
             "primary_error": cause, "preservation_errors": errors,
             "status": "ok" if all_lanes_ok and complete and not errors and not cause else "error"}
    try:
        _write_json(destination / "status.json", state)
    except Exception as exc:
        state["preservation_errors"].append(f"status save: {type(exc).__name__}: {exc}")
        state["status"] = "error"
    print(json.dumps({"results": str(destination), **state}), flush=True)
    return state


def run(config, profile, gpus, selected_tasks=None, *, gpu_check_only=False):
    settings_plan = plan(config, profile, gpus, selected_tasks)
    if config.get("evaluation_module") != EVALUATION_MODULE:
        raise ValueError("Unexpected evaluation module")
    verify_bootstraps(config, Path(__file__).resolve().parent)
    if shutil.disk_usage("/tmp").free < (80 + 10 * gpus) * 1024**3:
        raise ValueError("Insufficient task-local /tmp disk; never unpack onto OSS")
    started = time.perf_counter()
    from dlc_robotwin import prepare_runtime
    with heartbeat("shared-runtime-restoration"):
        project = prepare_runtime(config)
    sys.path[:0] = [str(project / "src"), str(project / "scripts")]
    from dlc_robotwin_scale import visible_devices
    from embodied_jev.robotwin_scale import read_official_step_limits, shard_tasks
    devices = visible_devices()
    if not 1 <= gpus <= len(devices):
        raise ValueError(f"Requested {gpus} GPU lanes but scheduler exposes {len(devices)}; mask is not broadened")
    selected = devices[:gpus]
    if any(d["compute_capability"] != [9, 0] for d in selected):
        raise ValueError("Pinned simulation runtime requires sm_90 GPUs")
    limits = config["mechanism_protocol"]["official_step_limits"]
    actual_limits = read_official_step_limits("/tmp/robotwin2/RoboTwin/env_cfg/task_config/_eval_step_limit.yml")
    if any(actual_limits.get(t) != limits[t] for t in settings_plan["settings"]["tasks"]):
        raise ValueError("Official task step limits differ from frozen mechanism protocol")
    if shard_tasks(settings_plan["settings"]["tasks"], gpus, limits) != settings_plan["shards"]:
        raise ValueError("Bootstrap and source task sharding disagree")
    for key in ("mechanism_manifest", "selection_metadata"):
        artifact = config[key]
        if checksum(project / artifact["path"]) != artifact["sha256"]:
            raise ValueError("Restored selection artifact hash mismatch: " + key)
    cpu_shards = None
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 4 * gpus:
            raise ValueError("Allocate at least four CPU cores per GPU lane")
        cpu_shards = [cpus[i::gpus] for i in range(gpus)]
    scratch = Path(tempfile.mkdtemp(prefix="robotwin2-mechanism-", dir="/tmp"))
    group_id = profile + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    destination = Path(config["output_root"]) / group_id
    destination.mkdir(parents=True, exist_ok=False)
    children, handles, configs, cleanup_errors = [], [], [], []
    primary_error = None
    def terminate(signum, frame):
        raise KeyboardInterrupt("DLC process terminated by signal " + str(signum))
    previous_handler = signal.signal(signal.SIGTERM, terminate)
    def aggregate_reports(reports, tasks, modes, count):
        return aggregate_in_runtime(project, reports, tasks, modes, count)
    try:
        _write_json(destination / "run.json", {"group_id": group_id, "project_sha256": config["project_sha256"],
                    "devices": selected, "original_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "plan": settings_plan, "restore_seconds": time.perf_counter() - started,
                    "local_scratch": str(scratch), "cpu_affinity": cpu_shards})
        for index, device in enumerate(selected):
            child_config = lane_config(config, settings_plan, index, device, destination, scratch)
            configs.append(child_config)
            lane = f"lane-{index:02d}"
            config_path = scratch / f"{lane}-job.json"
            _write_json(config_path, child_config)
            log = (scratch / f"{lane}-launcher.log").open("x")
            handles.append(log)
            command = [sys.executable, str(project / "scripts/dlc_robotwin.py"), "--config", str(config_path),
                       "--profile", profile, "--prepared"]
            if gpu_check_only:
                command.append("--gpu-check-only")
            affinity = (lambda ids=cpu_shards[index]: os.sched_setaffinity(0, ids)) if cpu_shards else None
            children.append(subprocess.Popen(command, env=lane_environment(device), stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=affinity))
            print(json.dumps({"lane": lane, "gpu_uuid": device["uuid"], "tasks": child_config["lane"]["tasks"],
                              "launcher_log": str(log.name), "checkpoints": child_config["mechanism_checkpoint_root"]}), flush=True)
        next_status = 0
        while any(child.poll() is None for child in children):
            if time.monotonic() >= next_status:
                print(json.dumps({"phase": "evaluation", "lane_statuses": [
                    {"lane": f"lane-{i:02d}", "exit_status": child.poll(), "running": child.poll() is None}
                    for i, child in enumerate(children)], "elapsed_seconds": round(time.perf_counter() - started, 1)}), flush=True)
                next_status = time.monotonic() + 30
            time.sleep(1)
    except BaseException as exc:
        primary_error = exc
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        for child in children:
            try:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=15)
            except Exception as exc:
                cleanup_errors.append(f"child cleanup: {type(exc).__name__}: {exc}")
        for handle in handles:
            try:
                handle.close()
            except Exception as exc:
                cleanup_errors.append(f"log close: {type(exc).__name__}: {exc}")
        state = finish_group(destination, scratch, configs, settings_plan, [c.poll() for c in children],
                             aggregate_reports, primary_error=primary_error, cleanup_errors=cleanup_errors,
                             total_seconds=time.perf_counter() - started, gpu_check_only=gpu_check_only)
    if primary_error is not None:
        raise primary_error
    return 0 if state["status"] == "ok" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", choices=("full", "smoke"), default="smoke")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--gpu-check-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.plan:
        print(json.dumps(plan(config, args.profile, args.gpus, args.tasks), indent=2), flush=True)
        return 0
    return run(config, args.profile, args.gpus, args.tasks, gpu_check_only=args.gpu_check_only)


if __name__ == "__main__":
    raise SystemExit(main())
