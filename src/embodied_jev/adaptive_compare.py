"""Paired LIBERO evaluation of learned VLA action reuse.

This first protocol is lockstep: physics waits during inference, for all modes.
Wall-clock metrics include every model and image-processing wait. It is not RTC
or evidence of real-time perturbation recovery on hardware.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import time

from .adaptive_policy import (ActionQueue, VisionGateClient, compare_image, gate_decision,
                              public_state, compact_gate_state, sparse_gate_due)
from .evaluation import Worker, load_manifest, wilson
from .phase2_compare import (Pi05Client, initial_fingerprint, save_frame,
                             visual_change, write_json)


PROTOCOL = "libero-pi05-decider-vision-reuse-v1-lockstep"
PROTOCOL_V2 = "libero-pi05-decider-vision-reuse-v2-lockstep"
NEW_MODES = {"pi05-decider-relaxed", "pi05-decider-compact", "pi05-decider-sparse"}
GATED_MODES = NEW_MODES | {"pi05-decider", "pi05-shadow"}
MODES = ("pi05-fixed", "pi05-long", "pi05-threshold", "pi05-shadow", "pi05-decider",
         "pi05-decider-relaxed", "pi05-decider-compact", "pi05-decider-sparse")


def protocol_version(args):
    return PROTOCOL_V2 if NEW_MODES.intersection(getattr(args, "modes", [])) or getattr(args, "warmup_calls", 0) else PROTOCOL


def gate_settings(args, mode):
    experimental = mode in NEW_MODES
    compact = mode in {"pi05-decider-compact", "pi05-decider-sparse"}
    return {
        "continue_threshold": getattr(args, "experimental_continue_threshold", .55) if experimental else args.continue_threshold,
        "evidence_threshold": getattr(args, "experimental_evidence_threshold", .65) if experimental else args.evidence_threshold,
        "compact": compact,
        "tile": getattr(args, "compact_tile_size", 128) if compact else args.tile_size,
    }


def gate_inputs(reference, current, queue, recent, prefix, settings):
    state = public_state(reference, current, queue, prefix, recent)
    if settings["compact"]:
        state = compact_gate_state(state)
    return state, compare_image(reference, current, tile=settings["tile"])


def warmup_models(args, case, directory):
    """Separate, recorded cold-start work; never advances an evaluation episode.

    Uses ordinary observations from a disposable worker on a development case.
    Timings/decisions here are not scored as task success or safety labels.
    """
    directory.mkdir(parents=True, exist_ok=False)
    worker = pi05 = gate = None
    started = time.monotonic()
    record = {"calls_per_variant": args.warmup_calls, "case": case, "pi05": [], "gate": {},
              "scope": "warmup/timing only; excluded from rollout comparisons, not evidence of safe reuse"}
    try:
        worker = Worker(args.worker_python, directory / "worker.log")
        packet = worker.request({"command": "reset", "backend": "libero", "case": case,
            "horizon": args.max_steps + args.settle_steps, "observation_mode": "vision",
            "control_mode": "skills", "policy_profile": "openpi_libero"}, timeout=300)
        for _ in range(args.settle_steps):
            packet = worker.request({"command": "step", "action": [0., 0., 0., 0., 0., 0., -1.], "capture": True})
        reference = packet["policy_input"]
        pi05 = Pi05Client(args.pi05_host, args.pi05_port)
        queue = ActionQueue(args.max_plan_steps)
        for _ in range(args.warmup_calls):
            tick = time.monotonic()
            chunk, _, _ = pi05.infer(reference)
            record["pi05"].append(time.monotonic() - tick)
            queue.replace(chunk)
        recent = []
        for action in queue.take(args.prefix_steps):
            previous = packet["policy_input"]["state"]
            packet = worker.request({"command": "step", "action": action, "capture": True, "allow_unbounded": True})
            after = packet["policy_input"]["state"]
            recent.append({"action": action, "state_delta": [float(b) - float(a) for a, b in zip(previous, after)]})
        if GATED_MODES.intersection(args.modes) and queue.remaining:
            gate = VisionGateClient(args.gate_url, timeout=args.gate_timeout)
            variants = ["pi05-decider"]
            if NEW_MODES.intersection(args.modes):
                variants.append("pi05-decider-compact")
            for variant in variants:
                settings = gate_settings(args, variant)
                state, image = gate_inputs(reference, packet["policy_input"], queue, recent, args.prefix_steps, settings)
                (directory / (variant + ".png")).write_bytes(image)
                write_json(directory / (variant + "-state.json"), state)
                samples = []
                record["gate"][variant] = samples
                for _ in range(args.warmup_calls):
                    tick = time.monotonic()
                    answer = gate.choose(state, image)
                    samples.append({"elapsed_seconds": time.monotonic() - tick, "answer": answer})
        record["complete"] = True
    finally:
        record["wall_seconds"] = time.monotonic() - started
        write_json(directory / "warmup.json", record)
        if gate:
            gate.close()
        if pi05:
            close = getattr(getattr(pi05, "policy", None), "close", None)
            if callable(close):
                close()
        if worker:
            worker.close()
    return record


def run_episode(args, case, mode, directory, fingerprint=None):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "frames").mkdir()
    (directory / "inputs").mkdir()
    row = {"case": case, "id": case["id"], "mode": mode, "protocol": protocol_version(args),
           "success": None, "status": "setup_error", "steps": 0, "frames": [],
           "decisions": [], "api_calls": [], "gate_errors": [], "pi05_calls": 0,
           "gate_calls": 0, "reused_steps": 0, "shadow": mode == "pi05-shadow",
           "audited_reused_steps": 0, "unaudited_reused_steps": 0, "gate_skipped": 0,
           "gate_fault_fallbacks": 0}
    worker = pi05 = gate = None
    started = time.monotonic()
    rollout_started = started
    try:
        worker = Worker(args.worker_python, directory / "worker.log")
        packet = worker.request({"command": "reset", "backend": "libero", "case": case,
            "horizon": args.max_steps + args.settle_steps, "observation_mode": "vision",
            "control_mode": "skills", "policy_profile": "openpi_libero"}, timeout=300)
        row["metadata"] = packet["metadata"]
        for _ in range(args.settle_steps):
            packet = worker.request({"command": "step", "action": [0., 0., 0., 0., 0., 0., -1.], "capture": True})
            if packet["success"]:
                raise ValueError("Task succeeded during settling")
        actual_fingerprint = initial_fingerprint(packet)
        if fingerprint is not None and fingerprint != actual_fingerprint:
            raise ValueError("Paired initial-state/image fingerprint mismatch")
        row.update(initial_fingerprint=actual_fingerprint, success=False, status="step_budget")
        pi05 = Pi05Client(args.pi05_host, args.pi05_port)
        if mode in GATED_MODES:
            gate = VisionGateClient(args.gate_url, timeout=args.gate_timeout)
            row["gate_runtime"] = gate.health()
        queue = ActionQueue(args.max_plan_steps)
        reference, recent = None, []
        gate_opportunity = 0
        sparse_faulted = False
        settings = gate_settings(args, mode)
        rollout_started = time.monotonic()
        row["frames"].append(save_frame(directory, 0, packet["policy_input"], 0., step=0))
        with (directory / "events.jsonl").open("x") as events:
            while row["steps"] < args.max_steps:
                if time.monotonic() - rollout_started >= args.timeout:
                    row["status"] = "time_budget"
                    break
                current = packet["policy_input"]
                index = len(row["decisions"])
                decision = {"index": index, "step": row["steps"],
                            "start_seconds": time.monotonic() - rollout_started,
                            "queue_generation": queue.generation, "remaining_before": queue.remaining,
                            "prediction_age_steps": queue.cursor}
                replan, reason = queue.remaining == 0, "queue_exhausted"
                if queue.remaining:
                    if mode in {"pi05-fixed", "pi05-shadow"}:
                        replan, reason = True, "fixed_prefix"
                    elif mode == "pi05-long":
                        replan, reason = False, "fixed_long_prefix"
                    elif mode == "pi05-threshold":
                        change = visual_change(reference, current)
                        replan = change >= args.visual_threshold
                        reason = "image_change_threshold"
                        decision["visual_change"] = change
                    else:
                        replan, reason = False, "decider_continue"
                    due = True
                    if gate is not None:
                        interval = getattr(args, "sparse_audit_interval", 8) if mode == "pi05-decider-sparse" else 1
                        due = not sparse_faulted and sparse_gate_due(gate_opportunity, interval)
                        decision.update(gate_opportunity=gate_opportunity, audit_interval=interval, gate_scheduled=due)
                        gate_opportunity += 1
                        if sparse_faulted:
                            replan, reason = True, "gate_fault_fixed_prefix"
                            row["gate_fault_fallbacks"] += 1
                        elif not due:
                            replan, reason = False, "sparse_unreviewed_continue"
                            row["gate_skipped"] += 1
                    if gate is not None and due:
                        call_started = time.monotonic()
                        state, image = gate_inputs(reference, current, queue, recent, args.prefix_steps, settings)
                        relative = f"inputs/{index:05d}-gate.png"
                        (directory / relative).write_bytes(image)
                        request_record = {"provider": "decider", "stage": "reuse_gate",
                                          "start_seconds": call_started - rollout_started,
                                          "output_tokens": 0}
                        row["gate_calls"] += 1
                        try:
                            answer = gate.choose(state, image)
                            requested = gate_decision(answer, settings["continue_threshold"], settings["evidence_threshold"])
                            decision.update(gate=answer, gate_state=state, gate_image=relative,
                                            gate_image_sha256=hashlib.sha256(image).hexdigest(),
                                            gate_recommendation=requested, gate_settings=settings)
                            request_record["input_tokens"] = answer.get("input_tokens")
                            if mode != "pi05-shadow":
                                replan, reason = requested == "replan", "decider_" + requested
                        except Exception as exc:
                            # An invalid/late decision never authorizes action reuse.
                            error = {"decision": index, "type": type(exc).__name__, "message": str(exc)[:300]}
                            row["gate_errors"].append(error)
                            decision["gate_error"] = error
                            replan, reason = True, "gate_error_replan"
                            sparse_faulted = mode == "pi05-decider-sparse"
                        request_record["end_seconds"] = time.monotonic() - rollout_started
                        request_record["elapsed_seconds"] = request_record["end_seconds"] - request_record["start_seconds"]
                        row["api_calls"].append(request_record)
                if replan:
                    if time.monotonic() - rollout_started >= args.timeout:
                        row["status"] = "time_budget"
                        break
                    call_started = time.monotonic()
                    chunk, latency, audit = pi05.infer(current)
                    row["pi05_calls"] += 1
                    queue.replace(chunk)
                    reference = current
                    row["api_calls"].append({"provider": "pi05", "stage": "action_prediction",
                        "start_seconds": call_started - rollout_started,
                        "end_seconds": time.monotonic() - rollout_started,
                        "elapsed_seconds": (time.monotonic() - call_started),
                        "input_tokens": None, "output_tokens": None})
                    decision.update(inference_latency_ms=latency, model_input_images=audit,
                                    predicted_chunk_length=len(chunk))
                else:
                    decision["inference_latency_ms"] = 0.
                actions = queue.take(args.prefix_steps)
                if not actions:
                    raise RuntimeError("No action available")
                decision.update(replanned=replan, source=reason, selection=reason,
                                chunk_length=len(queue.actions), action_chunk=actions,
                                executed_chunk_length=0, inference_end_seconds=time.monotonic() - rollout_started)
                row["decisions"].append(decision)
                for action in actions:
                    if row["steps"] >= args.max_steps or time.monotonic() - rollout_started >= args.timeout:
                        if time.monotonic() - rollout_started >= args.timeout:
                            row["status"] = "time_budget"
                        break
                    previous = packet["policy_input"]["state"]
                    packet = worker.request({"command": "step", "action": action,
                                             "capture": True, "allow_unbounded": True})
                    row["steps"] = packet["policy_input"]["step"] - args.settle_steps
                    after = packet["policy_input"]["state"]
                    recent.append({"action": action, "state_delta": [float(b) - float(a) for a, b in zip(previous, after)]})
                    recent = recent[-args.prefix_steps:]
                    decision["executed_chunk_length"] += 1
                    row["reused_steps"] += int(not replan)
                    if not replan:
                        row["audited_reused_steps"] += int("gate" in decision)
                        row["unaudited_reused_steps"] += int("gate" not in decision)
                    row["frames"].append(save_frame(directory, len(row["frames"]), packet["policy_input"],
                        time.monotonic() - rollout_started, step=row["steps"], action=action, decision_index=index))
                    if packet["success"] or packet["truncated"]:
                        row["success"] = bool(packet["success"])
                        row["status"] = "success" if packet["success"] else "step_budget"
                        break
                decision.update(end_step=row["steps"], end_seconds=time.monotonic() - rollout_started)
                events.write(json.dumps(decision, allow_nan=False) + "\n")
                events.flush()
                write_json(directory / "episode.json", row)
                print(json.dumps({"case": case["id"], "mode": mode, "step": row["steps"], "source": reason}), flush=True)
                if row["success"] or packet["truncated"]:
                    break
    except KeyboardInterrupt:
        row["status"] = "interrupted"
    except Exception as exc:
        row["status"] = "setup_error" if row["success"] is None else "runtime_error"
        row["error"] = {"type": type(exc).__name__, "message": str(exc)[:600]}
    finally:
        row["rollout_seconds"] = time.monotonic() - rollout_started
        row["wall_seconds"] = time.monotonic() - started
        if gate:
            gate.close()
        if pi05:
            policy = getattr(pi05, "policy", None)
            close = getattr(policy, "close", None)
            if callable(close):
                close()
        if worker:
            worker.close()
        write_json(directory / "episode.json", row)
    return row


def summarize(rows, modes, planned):
    result = {}
    for mode in modes:
        group = [row for row in rows if row["mode"] == mode]
        wins = sum(row["success"] is True for row in group)
        calls = [call for row in group for call in row["api_calls"]]
        def latency(provider):
            values = sorted(c["elapsed_seconds"] for c in calls if c["provider"] == provider)
            if not values:
                return {"count": 0, "median_seconds": None, "p95_seconds": None}
            return {"count": len(values), "median_seconds": statistics.median(values),
                    "p95_seconds": values[max(0, math.ceil(.95 * len(values)) - 1)]}
        fixed = {r["id"]: r for r in rows if r["mode"] == "pi05-fixed"}
        paired = [r["wall_seconds"] - fixed[r["id"]]["wall_seconds"] for r in group
                  if r["id"] in fixed and r.get("initial_fingerprint") is not None
                  and r.get("initial_fingerprint") == fixed[r["id"]].get("initial_fingerprint")]
        result[mode] = {"planned": planned, "recorded": len(group), "successes": wins,
            "success_rate": wins / len(group) if group else None,
            "wilson_95": wilson(wins, len(group)),
            "mean_wall_seconds": statistics.mean(r["wall_seconds"] for r in group) if group else None,
            "mean_rollout_seconds": statistics.mean(r.get("rollout_seconds", r["wall_seconds"]) for r in group) if group else None,
            "paired_cases_vs_fixed": len(paired),
            "mean_paired_wall_delta_vs_fixed": statistics.mean(paired) if paired else None,
            "mean_steps": statistics.mean(r["steps"] for r in group) if group else None,
            "pi05_calls": sum(r["pi05_calls"] for r in group),
            "gate_calls": sum(r["gate_calls"] for r in group),
            "gate_errors": sum(len(r["gate_errors"]) for r in group),
            "reused_steps": sum(r["reused_steps"] for r in group),
            "audited_reused_steps": sum(r.get("audited_reused_steps", 0) for r in group),
            "unaudited_reused_steps": sum(r.get("unaudited_reused_steps", 0) for r in group),
            "gate_skipped": sum(r.get("gate_skipped", 0) for r in group),
            "gate_fault_fallbacks": sum(r.get("gate_fault_fallbacks", 0) for r in group),
            "latency": {"pi05": latency("pi05"), "decider": latency("decider")},
            "pi05_inference_seconds": sum(c["elapsed_seconds"] for r in group for c in r["api_calls"] if c["provider"] == "pi05"),
            "gate_total_seconds": sum(c["elapsed_seconds"] for r in group for c in r["api_calls"] if c["provider"] == "decider"),
            "complete": len(group) == planned and all(r["status"] in {"success", "step_budget", "time_budget"} for r in group),
            "note": "All recorded attempts, including setup/runtime errors, remain in the denominator."}
    return result


def run(args):
    manifest = load_manifest(args.manifest)
    if manifest["backend"] != "libero":
        raise ValueError("Adaptive evaluation requires LIBERO")
    if not args.modes or len(set(args.modes)) != len(args.modes):
        raise ValueError("Modes must be unique")
    if (not 1 <= args.prefix_steps <= args.max_plan_steps <= 50 or not 1 <= args.max_steps <= 1000
            or not 0 <= args.settle_steps <= 50 or not 1 <= args.timeout <= 14400
            or not 0 < args.continue_threshold <= 1 or not 0 < args.evidence_threshold <= 1
            or not 0 <= args.visual_threshold <= 1 or not 128 <= args.tile_size <= 320
            or not .5 <= args.experimental_continue_threshold <= 1
            or not .5 <= args.experimental_evidence_threshold <= 1
            or not 64 <= args.compact_tile_size <= args.tile_size
            or not 1 <= args.sparse_audit_interval <= 100
            or not 0 <= args.warmup_calls <= 10):
        raise ValueError("Invalid adaptive protocol bounds")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    reproduction = output / "reproduction"
    reproduction.mkdir()
    hashes = {}
    for name in ("adaptive_compare.py", "adaptive_policy.py", "adaptive_codec.py", "phase2_compare.py", "benchmark_worker.py", "evaluation.py"):
        source = Path(__file__).with_name(name)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source, reproduction / name)
    adapter = Path(__file__).resolve().parents[2] / "scripts/serve_decider_vision.py"
    hashes["serve_decider_vision.py"] = hashlib.sha256(adapter.read_bytes()).hexdigest()
    shutil.copy2(adapter, reproduction / "serve_decider_vision.py")
    version = protocol_version(args)
    protocol = {"version": version, "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": manifest, "modes": args.modes, "source_sha256": hashes,
        "settings": vars(args), "execution_model": "lockstep: simulator pauses during ALL model waits",
        "policy_inputs": "RGB, instruction, proprioception, executed and pending VLA actions only",
        "action_source": "unmodified official pi05_libero actions for every mode",
        "experimental_thresholds": "development operating points, not calibrated success probabilities",
        "sparse_authority": "unscheduled boundaries continue original VLA actions WITHOUT Decider approval; report separately",
        "claim_boundary": "development action-reuse study; no RTC, edge, energy or unseen-task guarantee"}
    write_json(output / "protocol.json", protocol)
    if args.warmup_calls:
        warmup_models(args, manifest["cases"][0], output / "warmup")
    rows = []
    for case_index, case in enumerate(manifest["cases"]):
        fingerprint = None
        # Rotate order to reduce systematic warm-cache and thermal bias.
        order = args.modes[case_index % len(args.modes):] + args.modes[:case_index % len(args.modes)]
        for mode in order:
            row = run_episode(args, case, mode, output / f"{case['id']}--{mode}", fingerprint)
            fingerprint = fingerprint or row.get("initial_fingerprint")
            rows.append(row)
            report = {"protocol": version, "rows": rows,
                      "aggregate": summarize(rows, args.modes, len(manifest["cases"]))}
            write_json(output / "report.json", report)
            if row["status"] in {"setup_error", "runtime_error", "interrupted"} and not args.continue_on_error:
                return report
    return report


def add_arguments(parser):
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker-python", required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["pi05-fixed", "pi05-long", "pi05-threshold", "pi05-decider"])
    parser.add_argument("--pi05-host", default="127.0.0.1")
    parser.add_argument("--pi05-port", type=int, default=8000)
    parser.add_argument("--gate-url", default="http://127.0.0.1:8016")
    parser.add_argument("--gate-timeout", type=float, default=30)
    parser.add_argument("--prefix-steps", type=int, default=5)
    parser.add_argument("--max-plan-steps", type=int, default=20)
    parser.add_argument("--continue-threshold", type=float, default=.8)
    parser.add_argument("--evidence-threshold", type=float, default=.8)
    parser.add_argument("--visual-threshold", type=float, default=.03)
    parser.add_argument("--tile-size", type=int, default=224)
    parser.add_argument("--experimental-continue-threshold", type=float, default=.55)
    parser.add_argument("--experimental-evidence-threshold", type=float, default=.65)
    parser.add_argument("--compact-tile-size", type=int, default=128)
    parser.add_argument("--sparse-audit-interval", type=int, default=8)
    parser.add_argument("--warmup-calls", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--continue-on-error", action="store_true")
