"""Outcome collection and conditional JEV evaluation; planning is CPU-only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

sys.dont_write_bytecode = True
from dlc_robotwin_mechanism import (_stdlib_shards, _write_json, checksum,
    finish_group, heartbeat, lane_environment)

MODULES = {"collect": "embodied_jev.robotwin_counterfactual_compare",
           "evaluate": "embodied_jev.robotwin_hierarchical_compare"}
BOOTSTRAPS = ("dlc_robotwin.py", "dlc_robotwin_mechanism.py", "dlc_robotwin_research.py")


def plan(config, stage, profile, gpus):
    if stage not in MODULES or profile not in {"smoke", "pilot", "full"}:
        raise ValueError("Unknown research stage/profile")
    if profile == "smoke" and stage != "evaluate":
        raise ValueError("Smoke is evaluate-only: use --stage evaluate --profile smoke, or --stage collect --profile pilot for terminal labels")
    protocol = config["research_protocol"]
    tasks = list(protocol["tasks"] if profile == "full" else protocol["pilot_tasks"])
    if (not tasks or len(tasks) != len(set(tasks)) or
            any(not re.fullmatch(r"[a-z][a-z0-9_]{0,70}", t) for t in tasks)):
        raise ValueError("Expected safe unique tasks")
    if type(gpus) is not int or not 1 <= gpus <= len(tasks):
        raise ValueError("Use one GPU lane per task at most")
    if profile == "smoke":
        tasks = tasks[:gpus]
    modes = list(protocol["modes"]) if stage == "evaluate" else []
    if stage == "evaluate" and (len(modes) != 8 or len(set(modes)) != 8 or "pi05-native" not in modes):
        raise ValueError("Expected all eight preregistered evaluation arms")
    start = protocol[stage + "_seed_start"]
    other = protocol[("evaluate" if stage == "collect" else "collect") + "_seed_start"]
    if type(start) is not int or start < 3000 or abs(start - other) < protocol["seed_budget"]:
        raise ValueError("Collection and evaluation seed ranges must be disjoint")
    starts = [protocol["collect_seed_start"], protocol["evaluate_seed_start"],
              protocol["evaluate_seed_start"] + protocol["smoke_seed_offset"]]
    if any(type(value) is not int or value < 3000 for value in starts):
        raise ValueError("Final seed ranges must exclude historical development seeds")
    if any(abs(a-b) < protocol["seed_budget"] for i,a in enumerate(starts) for b in starts[i+1:]):
        raise ValueError("Training, evaluation, and infrastructure smoke seed ranges must not overlap")
    if profile == "smoke":
        start += protocol["smoke_seed_offset"]
    count = {"smoke": 1, "pilot": 2, "full": 5}[profile]
    settings = {"tasks": tasks, "modes": modes, "seed_start": start,
                "seeds_per_task": count, "seed_budget": protocol["seed_budget"],
                "max_steps": 60 if profile == "smoke" else 0,
                "task_config": "demo_clean", "episode_timeout": 2400,
                "stable_case_order": True, "compact_report": True,
                "continue_preparation_errors": False, "continue_runtime_errors": True}
    scenes = len(tasks) * count
    if stage == "collect":
        settings.update(anchors_per_scene=protocol["anchors_per_scene"],
                        anchor_start_step=protocol["anchor_start_step"],
                        replicates=protocol["replicates"], phase="intervention_budget",
                        save_media=True, warmup=True)
        episodes = scenes * settings["anchors_per_scene"] * settings["replicates"] * 3
    else:
        settings["require_gate_success"] = True
        episodes = scenes * len(modes)
    return {"protocol": protocol["protocol"], "stage": stage, "profile": profile, "gpu_lanes": gpus, "settings": settings,
            "shards": _stdlib_shards(tasks, gpus, protocol["official_step_limits"]),
            "planned_scenes": scenes, "planned_episodes": episodes,
            "planned_donor_rollouts": scenes if stage == "collect" else 0,
            "requested_scope": "hard-task-" + profile,
            "scope_note": ("Same-state I/B branches; interval labels masked. Two replicates measure pilot variability, not high-confidence effects."
                           if stage == "collect" else "Frozen Decider mechanism exploration; not trained-model validation."),
            "smoke_note": "60-step infrastructure check, not a success-rate study" if profile == "smoke" else None}


def lane_config(config, value, index, device, destination, scratch):
    lane = f"lane-{index:02d}"
    checkpoint = str(Path(destination) / lane / "checkpoints")
    settings = {**value["settings"], "tasks": value["shards"][index],
                "mechanism_checkpoint_root": checkpoint}
    return {**config, "evaluation_module": MODULES[value["stage"]],
            "profiles": {value["profile"]: settings}, "output_root": str(destination),
            "result_id": lane, "local_scratch_dir": str(Path(scratch) / lane),
            "mechanism_checkpoint_root": checkpoint,
            "pi05_port": 8125 + 4 * index, "gate_port": 8126 + 4 * index,
            "lane": {"index": index, "device": device, "tasks": settings["tasks"]}}


def verify_bootstraps(config, folder):
    if set(config.get("bootstrap_sha256", {})) != set(BOOTSTRAPS):
        raise ValueError("Missing research bootstrap hashes")
    for name, digest in config["bootstrap_sha256"].items():
        if checksum(Path(folder) / name) != digest:
            raise ValueError("Bootstrap hash mismatch: " + name)


def aggregate_in_runtime(project, stage, settings, reports):
    args = [reports, settings["tasks"]]
    if stage == "collect":
        args.extend([settings["seeds_per_task"], settings["anchors_per_scene"], settings["replicates"]])
    else:
        args.extend([settings["modes"], settings["seeds_per_task"]])
    code = (f"import json,sys; from {MODULES[stage]} import aggregate_reports; "
            "print(json.dumps(aggregate_reports(*json.load(sys.stdin)),allow_nan=False))")
    result = subprocess.run(["/tmp/phase2-bootstrap/venvs/phase2/bin/python", "-c", code],
                            input=json.dumps(args, allow_nan=False), capture_output=True, text=True,
                            timeout=300, check=True, env={**os.environ, "PYTHONPATH": str(project / "src"),
                                                       "PYTHONDONTWRITEBYTECODE": "1"})
    return json.loads(result.stdout)


def run(config, stage, profile, gpus):
    value = plan(config, stage, profile, gpus)
    verify_bootstraps(config, Path(__file__).resolve().parent)
    root = Path(config["output_root"])
    if not root.is_relative_to(Path("/mnt/oss/users/zyh/experiments")) or ".." in root.parts:
        raise ValueError("Results must stay inside the user's personal experiment directory")
    if shutil.disk_usage("/tmp").free < (80 + 10 * gpus) * 1024**3:
        raise ValueError("Need task-local /tmp capacity; never unpack onto OSS")
    started = time.perf_counter()
    from dlc_robotwin import prepare_runtime
    with heartbeat("shared-runtime-restoration"):
        project = prepare_runtime(config)
    sys.path[:0] = [str(project / "scripts"), str(project / "src")]
    from dlc_robotwin_scale import visible_devices
    from embodied_jev.robotwin_scale import read_official_step_limits
    selected = visible_devices()[:gpus]
    if len(selected) != gpus or any(d["compute_capability"] != [9, 0] for d in selected):
        raise ValueError("Pinned runtime requires enough allocated sm_90 GPUs; allocation is never broadened")
    limits = read_official_step_limits("/tmp/robotwin2/RoboTwin/env_cfg/task_config/_eval_step_limit.yml")
    if any(limits.get(t) != config["research_protocol"]["official_step_limits"][t] for t in value["settings"]["tasks"]):
        raise ValueError("Task limits differ from the frozen protocol")
    manifest = config["research_manifest"]
    if checksum(project / manifest["path"]) != manifest["sha256"]:
        raise ValueError("Research manifest hash mismatch")
    if json.loads((project / manifest["path"]).read_text()) != config["research_protocol"]:
        raise ValueError("Inline research protocol differs from archived manifest")
    cpu_shards = None
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 4 * gpus:
            raise ValueError("Allocate at least four CPU cores per GPU lane")
        cpu_shards = [cpus[i::gpus] for i in range(gpus)]
    scratch = Path(tempfile.mkdtemp(prefix="robotwin2-research-", dir="/tmp"))
    group_id = stage + "-" + profile + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    destination = root / group_id
    destination.mkdir(parents=True, exist_ok=False)
    children, handles, configs, errors = [], [], [], []
    cause = None
    def terminate(signum, frame):
        raise KeyboardInterrupt("DLC terminated by signal " + str(signum))
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        _write_json(destination / "run.json", {"group_id": group_id, "plan": value,
                    "project_sha256": config["project_sha256"], "devices": selected,
                    "local_scratch": str(scratch), "cpu_affinity": cpu_shards,
                    "original_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
        for index, device in enumerate(selected):
            child = lane_config(config, value, index, device, destination, scratch)
            configs.append(child)
            path = scratch / f"lane-{index:02d}-job.json"
            _write_json(path, child)
            log = (scratch / f"lane-{index:02d}-launcher.log").open("x")
            handles.append(log)
            command = [sys.executable, str(project / "scripts/dlc_robotwin.py"), "--config", str(path),
                       "--profile", profile, "--prepared"]
            affinity = (lambda ids=cpu_shards[index]: os.sched_setaffinity(0, ids)) if cpu_shards else None
            children.append(subprocess.Popen(command, env=lane_environment(device), stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=affinity))
            print(json.dumps({"stage": stage, "lane": index, "gpu": device["uuid"],
                              "tasks": child["lane"]["tasks"], "checkpoints": child["mechanism_checkpoint_root"]}), flush=True)
        next_status = 0
        while any(p.poll() is None for p in children):
            if time.monotonic() >= next_status:
                print(json.dumps({"stage": stage, "results": str(destination),
                                  "lane_exit_statuses": [p.poll() for p in children],
                                  "elapsed_seconds": round(time.perf_counter() - started, 1)}), flush=True)
                next_status = time.monotonic() + 30
            time.sleep(1)
    except BaseException as exc:
        cause = exc
    finally:
        signal.signal(signal.SIGTERM, previous)
        for process in children:
            try:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=15)
            except Exception as exc:
                errors.append("cleanup: " + repr(exc))
        for handle in handles:
            handle.close()
        state = finish_group(destination, scratch, configs, value, [p.poll() for p in children],
            lambda reports, *_: aggregate_in_runtime(project, stage, value["settings"], reports),
            primary_error=cause, cleanup_errors=errors, total_seconds=time.perf_counter() - started)
    if cause is not None:
        raise cause
    return 0 if state["status"] == "ok" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("collect", "evaluate", "all"), default="all")
    parser.add_argument("--profile", choices=("smoke", "pilot", "full"), default="pilot")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    stages = list(MODULES) if args.stage == "all" else [args.stage]
    if args.plan:
        print(json.dumps([plan(config, stage, args.profile, args.gpus) for stage in stages], indent=2))
        return 0
    for stage in stages:
        status = run(config, stage, args.profile, args.gpus)
        if status:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
