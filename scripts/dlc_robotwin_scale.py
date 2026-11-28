"""One DLC worker, N independent GPU evaluation lanes; not distributed training."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from dlc_robotwin import checksum, prepare_runtime


def visible_devices():
    """Enumerate ONLY devices exposed through this process's CUDA device mask."""
    cuda = ctypes.CDLL("libcuda.so.1")
    def check(status):
        if status != 0:
            raise RuntimeError("CUDA driver enumeration failed: " + str(status))
    check(cuda.cuInit(0))
    count = ctypes.c_int()
    check(cuda.cuDeviceGetCount(ctypes.byref(count)))
    devices = []
    for index in range(count.value):
        handle, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        check(cuda.cuDeviceGet(ctypes.byref(handle), index))
        name, bus, identifier = ctypes.create_string_buffer(128), ctypes.create_string_buffer(32), (ctypes.c_ubyte * 16)()
        check(cuda.cuDeviceGetName(name, len(name), handle))
        check(cuda.cuDeviceGetPCIBusId(bus, len(bus), handle))
        get_uuid = getattr(cuda, "cuDeviceGetUuid_v2", cuda.cuDeviceGetUuid)
        check(get_uuid(ctypes.byref(identifier), handle))
        check(cuda.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), handle))
        devices.append({"visible_index": index, "name": name.value.decode(),
                        "uuid": "GPU-" + str(uuid.UUID(bytes=bytes(identifier))),
                        "pci_bus_id": bus.value.decode(), "compute_capability": [major.value, minor.value]})
    return devices


def profile_settings(config, profile, selected_tasks=None):
    protocol = config["full_protocol"]
    checkpoint_replay = bool(config.get("checkpoint_reference"))
    if checkpoint_replay and profile == "full-randomized":
        raise ValueError("Clean-scene reference checkpoints cannot be replayed in randomized scenes")
    settings = {"modes": protocol["modes"], "seed_start": protocol["seed_start"],
                "seeds_per_task": protocol["seeds_per_task"], "seed_budget": protocol["seed_budget"],
                "max_steps": 0, "sparse_interval": protocol["sparse_interval"],
                "continue_threshold": protocol["continue_threshold"], "evidence_threshold": protocol["evidence_threshold"],
                "random_replan_probability": protocol["random_replan_probability"],
                "stable_case_order": True, "compact_report": True, "task_config": "demo_clean",
                "continue_preparation_errors": True, "continue_runtime_errors": True}
    if checkpoint_replay:
        settings.update(cases_manifest=config["checkpoint_reference"]["manifest"],
                        cases_manifest_sha256=config["checkpoint_reference"]["manifest_sha256"])
    if profile == "smoke":
        tasks = ["open_microwave", "open_laptop", "handover_block", "lift_pot",
                 "stack_bowls_three", "put_bottles_dustbin", "stack_blocks_two", "click_bell"]
        settings.update(seed_start=protocol["seed_start"] if checkpoint_replay else 7,
                        seeds_per_task=1, seed_budget=30, max_steps=40,
                        continue_preparation_errors=False, continue_runtime_errors=False, require_gate_success=True)
    else:
        tasks = sorted(protocol["official_step_limits"])
        if profile == "full-randomized":
            settings["task_config"] = "demo_randomized"
    if selected_tasks:
        if len(set(selected_tasks)) != len(selected_tasks) or set(selected_tasks) - set(protocol["official_step_limits"]):
            raise ValueError("Unknown or duplicate selected tasks")
        tasks = selected_tasks
    settings["tasks"] = tasks
    return settings


def plan(config, profile, gpus, selected_tasks=None):
    from embodied_jev.robotwin_scale import shard_tasks
    settings = profile_settings(config, profile, selected_tasks)
    # A smoke checks exactly one distinct task on every requested GPU.
    if profile == "smoke":
        settings["tasks"] = settings["tasks"][:gpus]
    shards = shard_tasks(settings["tasks"], gpus, config["full_protocol"]["official_step_limits"])
    return {"profile": profile, "gpu_lanes": gpus, "settings": settings, "shards": shards,
            "planned_episodes": len(settings["tasks"]) * settings["seeds_per_task"] * len(settings["modes"]),
            "pairing": "Frozen reference scene fingerprints and exact JEV-call steps" if config.get("checkpoint_reference") else "All three routes for a scene run sequentially in one GPU lane",
            "random_control": "Probability matched from development data; realized request counts may differ"}


def load_protocol_helpers(project):
    sys.path.insert(0, str(project / "src"))
    sys.path.insert(0, str(project / "scripts"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", choices=("smoke", "full-clean", "full-randomized"), default="smoke")
    parser.add_argument("--gpus", type=int, default=1,
                        help="GPU evaluation lanes; defaults to one allocated GPU")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--plan", action="store_true", help="Read-only work plan, no environment restoration or GPU use")
    parser.add_argument("--gpu-check-only", action="store_true")
    parser.add_argument("--debug-existing-base", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    # Local source permits a read-only plan without restoring any environment.
    local_project = Path(__file__).resolve().parents[1]
    if (local_project / "src/embodied_jev/robotwin_scale.py").is_file():
        load_protocol_helpers(local_project)
    if args.plan:
        try:
            value = plan(config, args.profile, args.gpus, args.tasks)
        except ModuleNotFoundError:
            # Published bootstrap plan is entirely stdlib and does not unpack.
            limits = config["full_protocol"]["official_step_limits"]
            settings = profile_settings(config, args.profile, args.tasks)
            if args.profile == "smoke":
                settings["tasks"] = settings["tasks"][:args.gpus]
            if not 1 <= args.gpus <= len(settings["tasks"]):
                raise ValueError("GPU count exceeds selected task count")
            shards, loads = [[] for _ in range(args.gpus)], [0] * args.gpus
            for task in sorted(settings["tasks"], key=lambda t: (-limits[t], t)):
                i = min(range(args.gpus), key=lambda x: (loads[x], x))
                shards[i].append(task)
                loads[i] += limits[task]
            value = {"profile": args.profile, "gpu_lanes": args.gpus, "settings": settings, "shards": shards,
                     "planned_episodes": len(settings["tasks"]) * settings["seeds_per_task"] * len(settings["modes"])}
        print(json.dumps(value, indent=2), flush=True)
        return
    started = time.perf_counter()
    devices = visible_devices()
    if not 1 <= args.gpus <= len(devices):
        raise ValueError(f"Requested {args.gpus} GPUs but scheduler exposes {len(devices)}; no device mask is broadened")
    selected = devices[:args.gpus]
    if any(d["compute_capability"] != [9, 0] for d in selected):
        raise ValueError("This pinned simulation runtime requires sm_90 GPUs")
    if shutil.disk_usage("/tmp").free < (80 + 10 * args.gpus) * 1024**3:
        raise ValueError("Insufficient task-local /tmp disk for shared runtime and lane outputs")
    project = prepare_runtime(config, debug_existing_base=args.debug_existing_base)
    load_protocol_helpers(project)
    from embodied_jev.robotwin_scale import merge_reports, read_official_step_limits
    settings_plan = plan(config, args.profile, args.gpus, args.tasks)
    # Verify the frozen task catalogue against the source actually restored.
    source_limits = read_official_step_limits("/tmp/robotwin2/RoboTwin/env_cfg/task_config/_eval_step_limit.yml")
    if source_limits != config["full_protocol"]["official_step_limits"]:
        raise ValueError("Official task catalogue or step limits differ from the frozen protocol")
    scratch = Path(tempfile.mkdtemp(prefix="robotwin2-full50-", dir="/tmp"))
    group_id = args.profile + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    destination = Path(config["output_root"]) / group_id
    destination.mkdir(parents=True, exist_ok=False)
    cpu_shards = None
    if hasattr(os, "sched_getaffinity"):
        cpu_ids = sorted(os.sched_getaffinity(0))
        if len(cpu_ids) < 4 * args.gpus:
            raise ValueError("Allocate at least four CPU cores per GPU lane")
        cpu_shards = [cpu_ids[i::args.gpus] for i in range(args.gpus)]
    manifest = {"group_id": group_id, "project_sha256": config["project_sha256"], "devices": selected,
                "original_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "plan": settings_plan, "debug_existing_base": args.debug_existing_base,
                "restore_seconds": time.perf_counter() - started, "local_scratch": str(scratch), "cpu_affinity": cpu_shards}
    (destination / "run.json").write_text(json.dumps(manifest, indent=2))
    print("Group results: " + str(destination), flush=True)
    children, handles, statuses, configs = [], [], [], []
    def terminate(signum, frame):
        raise KeyboardInterrupt("DLC process terminated")
    signal.signal(signal.SIGTERM, terminate)
    try:
        for index, (device, tasks) in enumerate(zip(selected, settings_plan["shards"])):
            lane = f"lane-{index:02d}"
            settings = {**settings_plan["settings"], "tasks": tasks}
            child_config = {**config, "profiles": {args.profile: settings}, "output_root": str(destination),
                            "result_id": lane, "local_scratch_dir": str(scratch / lane),
                            "pi05_port": 8125 + 4 * index, "gate_port": 8126 + 4 * index,
                            "lane": {"index": index, "device": device, "tasks": tasks}}
            configs.append(child_config)
            path = scratch / f"{lane}-job.json"
            path.write_text(json.dumps(child_config, indent=2))
            log = (scratch / f"{lane}-launcher.log").open("x")
            handles.append(log)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": device["uuid"],
                   "ROBOTWIN_RENDER_DEVICE": "cuda:0", "ROBOTWIN_EXPECTED_PCI_BUS_ID": device["pci_bus_id"],
                   "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            command = [sys.executable, str(Path(__file__).with_name("dlc_robotwin.py")), "--config", str(path),
                       "--profile", args.profile, "--prepared"]
            if args.debug_existing_base:
                command.append("--debug-existing-base")
            if args.gpu_check_only:
                command.append("--gpu-check-only")
            affinity = (lambda cpu_ids=cpu_shards[index]: os.sched_setaffinity(0, cpu_ids)) if cpu_shards else None
            children.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True, preexec_fn=affinity))
            print(json.dumps({"lane": lane, "gpu_uuid": device["uuid"], "tasks": tasks, "log": str(log.name)}), flush=True)
        while any(child.poll() is None for child in children):
            time.sleep(1)
        statuses = [child.returncode for child in children]
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for log in handles:
            log.close()
        reports, aggregation_errors = [], []
        for index, child_config in enumerate(configs):
            local = Path(child_config["local_scratch_dir"]) / "output/evaluation/report.json"
            if local.is_file():
                try:
                    report = json.loads(local.read_text())
                    for row in report.get("rows", []):
                        row["lane"] = index
                        row["audit_archive"] = f"lane-{index:02d}/results.tar.gz"
                    reports.append(report)
                except (ValueError, KeyError, TypeError) as error:
                    aggregation_errors.append(f"lane-{index:02d}: {type(error).__name__}: {error}")
            source_log = scratch / f"lane-{index:02d}-launcher.log"
            if source_log.is_file():
                # One log object per lane, not per-frame/object OSS writes.
                shutil.copyfile(source_log, destination / source_log.name)
        statuses = statuses or [child.poll() for child in children]
        report = None
        if not args.gpu_check_only:
            try:
                report = merge_reports(reports, settings_plan["settings"]["tasks"],
                                       settings_plan["settings"]["modes"], settings_plan["settings"]["seeds_per_task"])
                report["profile"] = args.profile
                report["task_config"] = settings_plan["settings"]["task_config"]
                report["protocol"] = f"robotwin2-full50-{report['task_config']}-v1"
                report["scope"] = "50-task extension of frozen Decider scheduling; VLA is cotrained, gate is third-party Mapika"
                report["requested_scope"] = "full-catalog" if len(settings_plan["settings"]["tasks"]) == 50 else "explicit-task-subset"
                if config.get("checkpoint_reference"):
                    from embodied_jev.robotwin_checkpoint import compare_with_reference
                    frozen = config["checkpoint_reference"]
                    source = project / frozen["report"]
                    if checksum(source) != frozen["report_sha256"]:
                        raise ValueError("Reference report hash mismatch")
                    report["protocol"] = "robotwin2-frozen-jev-checkpoint-replan-v1"
                    report["scope"] = "Supplementary exact JEV-checkpoint replay; new VLA calls replace every observed reference JEV call"
                    report["reference_run"] = frozen["run"]
                    report["reference_comparison"] = (
                        {"scope": "40-step interface smoke only; no success-rate comparison against full reference rollouts"}
                        if args.profile == "smoke" else compare_with_reference(json.loads(source.read_text()), report))
                (destination / "report.json").write_text(json.dumps(report, indent=2))
            except (ValueError, KeyError, TypeError) as error:
                aggregation_errors.append(f"merge: {type(error).__name__}: {error}")
        state = {"lane_exit_statuses": statuses, "all_lanes_ok": len(statuses) == args.gpus and all(s == 0 for s in statuses),
                 "gpu_check_only": args.gpu_check_only, "total_job_seconds": time.perf_counter() - started,
                 "debug_existing_base": args.debug_existing_base,
                 "aggregation_errors": aggregation_errors,
                 "evaluation_complete": None if args.gpu_check_only else bool(report and report["complete"] and not aggregation_errors)}
        (destination / "status.json").write_text(json.dumps(state, indent=2))
        print(json.dumps({"results": str(destination), **state}), flush=True)
    if not state["all_lanes_ok"] or (not args.gpu_check_only and not state["evaluation_complete"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
