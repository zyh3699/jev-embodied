"""Official RoboTwin reset/expert-check/step in an isolated SAPIEN process."""
import contextlib
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import random
import sys
import traceback


def audit_physics_state(env, rng_sha256):
    """Private read-only replay evidence; never append this to observations.

    Unsupported simulator bindings are reported as incomplete, not replaced by
    fabricated zero velocities. This audits available state, not contact caches.
    """
    errors = []
    def vector(value, allow_empty=False):
        if hasattr(value, "tolist"):
            value = value.tolist()
        result = [float(x) for x in value]
        if (not result and not allow_empty) or not all(math.isfinite(x) for x in result):
            raise ValueError("Missing/non-finite audit vector")
        return result
    def call(obj, *names):
        for name in names:
            method = getattr(obj, name, None)
            if callable(method):
                return method()
        raise ValueError("Unavailable audit method " + "/".join(names))
    def pose(obj, root=False):
        value = call(obj, *(('get_root_pose', 'get_pose') if root else ('get_pose',)))
        return {"p": vector(value.p), "q": vector(value.q)}
    def name(obj, index):
        value = getattr(obj, "name", None)
        if value is None and callable(getattr(obj, "get_name", None)):
            value = obj.get_name()
        return str(value or "unnamed") + "#" + str(index)
    actors, articulations = {}, {}
    scene = getattr(env, "scene", None)
    for kind, target in (("actors", actors), ("articulations", articulations)):
        try:
            objects = list(call(scene, "get_all_" + kind))
            if not objects:
                raise ValueError("Empty " + kind + " audit inventory")
        except Exception as exc:
            errors.append(kind + ": " + str(exc))
            continue
        for index, obj in enumerate(objects):
            try:
                item = {"pose": pose(obj, root=kind == "articulations")}
                if kind == "articulations":
                    item.update(qpos=vector(call(obj, "get_qpos"), allow_empty=True),
                                qvel=vector(call(obj, "get_qvel"), allow_empty=True))
                    item["root_linear_velocity"] = vector(call(obj, "get_root_velocity", "get_velocity"))
                    item["root_angular_velocity"] = vector(call(obj, "get_root_angular_velocity", "get_angular_velocity"))
                    # Available controller targets strengthen, but do not certify, replay.
                    joints = getattr(obj, "get_active_joints", lambda: [])()
                    item["available_drive_targets"] = [
                        {field: vector(getattr(joint, method)()) if hasattr(getattr(joint, method)(), "__iter__")
                         else float(getattr(joint, method)())
                         for field, method in (("position", "get_drive_target"), ("velocity", "get_drive_velocity_target"))
                         if callable(getattr(joint, method, None))} for joint in joints]
                else:
                    kind_value = getattr(obj, "type", None)
                    if callable(getattr(obj, "get_type", None)):
                        kind_value = obj.get_type()
                    static = str(kind_value).lower() == "static" or type(obj).__name__ == "ActorStatic"
                    item["body_type"] = "static" if static else "nonstatic_or_unspecified"
                    for field, methods in (("linear_velocity", ("get_velocity", "get_linear_velocity")),
                                           ("angular_velocity", ("get_angular_velocity",))):
                        if static and not any(callable(getattr(obj, method, None)) for method in methods):
                            item[field] = [0., 0., 0.]
                            item["velocity_source"] = "explicitly static physics actor"
                        else:
                            item[field] = vector(call(obj, *methods))
                target[name(obj, index)] = item
            except Exception as exc:
                errors.append(kind + "[" + str(index) + "]: " + str(exc))
    counters = {key: getattr(env, key) for key in ("take_action_cnt", "step_lim", "eval_success", "plan_success")
                if type(getattr(env, key, None)) in (int, float, bool, str)}
    if "take_action_cnt" not in counters:
        errors.append("Missing task action counter")
    if not rng_sha256:
        errors.append("Missing RNG audit")
    result = {"schema": "robotwin-audit-v1", "complete": not errors, "errors": errors,
              "actors": actors, "articulations": articulations,
              "task_counters": counters, "rng_sha256": rng_sha256,
              "coverage": "available poses/velocities/qpos/qvel/drive targets/counters/RNG; no hidden contact-cache certificate"}
    try:
        json.dumps(result, allow_nan=False)
    except ValueError:
        result.update(complete=False, errors=errors + ["Non-finite audit state"])
        # Do not send invalid JSON even when an optional target is non-finite.
        result["actors"], result["articulations"] = {}, {}
    return result


def main():
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    root = Path(os.environ["ROBOTWIN_ROOT"])
    os.chdir(root)
    for path in (root, root / "scripts", root / "XPolicyLab", root / "description/utils"):
        sys.path.insert(0, str(path))
    import numpy as np
    import torch
    from embodied_jev.robotwin_device import configure_render_device
    render_device = configure_render_device()
    import eval_policy_xpolicylab as native
    from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state
    from embodied_jev.robotwin_protocol import CAMERAS, encode_image, action_chunk
    info = get_robot_action_dim_info("aloha_agilex")
    dimension = sum(info["arm_dim"]) + sum(info["ee_dim"])
    env = None
    prompt = None

    def observation(capture):
        obs = native.robotwin_obs_to_xpolicylab(env.get_obs(), instruction=prompt, task_env=env)
        result = {"state": pack_robot_state(obs, "joint", info).tolist(), "prompt": prompt}
        if capture:
            keys = {"cam_high": "cam_head", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
            result["images"] = {key: encode_image(np.asarray(obs["vision"][keys[key]]["color"], dtype=np.uint8)) for key in CAMERAS}
        return result

    try:
        for line in sys.stdin:
            try:
                message = json.loads(line)
                command = message["command"]
                if command == "close":
                    break
                if command in ("prepare", "reset"):
                    if env is not None:
                        native.safe_close_env(env, clear_cache=True)
                    case = message["case"]
                    random.seed(case["seed"])
                    np.random.seed(case["seed"])
                    torch.manual_seed(case["seed"])
                    env = native.class_decorator(case["task"])
                    args, embodiment = native.load_task_args({"task_name": case["task"], "task_config": case.get("task_config", "demo_clean"), "policy_name": "Pi_05"})
                    args.update(eval_mode=True, render_freq=0, save_data=False)
                    env.setup_demo(now_ep_num=0, seed=case["seed"], is_test=True, **args)
                    if command == "prepare":
                        episode_info = env.play_once()
                        eligible = bool(env.plan_success and env.check_success())
                        prompt = native.build_instruction(args, episode_info, "seen", 1, case["seed"])
                        result = {"eligible": eligible, "prompt": prompt, "render_device": render_device}
                    else:
                        prompt = case["prompt"]
                        env.set_instruction(instruction=prompt)
                        result = {"observation": observation(True), "robot_info": info,
                                  "dimension": dimension, "step_limit": env.step_lim,
                                  "success": bool(env.eval_success), "terminal": native.is_episode_end(env),
                                  "render_device": render_device}
                elif command == "step":
                    action = action_chunk([message["action"]], dimension)[0]
                    flat, kind = native.xpolicylab_action_to_robotwin(action, action_type="joint")
                    env.take_action(flat, action_type=kind)
                    result = {"observation": observation(message.get("capture", False) or native.is_episode_end(env)),
                              "success": bool(env.eval_success), "terminal": native.is_episode_end(env),
                              "native_action_count": env.take_action_cnt}
                elif command == "audit_state":
                    if env is None:
                        raise ValueError("Audit requires a reset environment")
                    rng = {"python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
                           "numpy": hashlib.sha256(pickle.dumps(np.random.get_state(), protocol=4)).hexdigest(),
                           "torch_cpu": hashlib.sha256(torch.random.get_rng_state().cpu().numpy().tobytes()).hexdigest()}
                    if torch.cuda.is_initialized():
                        rng["torch_cuda"] = [hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
                                             for state in torch.cuda.get_rng_state_all()]
                    result = {"audit_state": audit_physics_state(env, rng)}
                else:
                    raise ValueError("Unknown worker command")
                result["ok"] = True
            except Exception as exc:
                traceback.print_exc()
                result = {"ok": False, "error": type(exc).__name__, "message": str(exc)}
            output.write(json.dumps(result, allow_nan=False) + "\n")
            output.flush()
    finally:
        if env is not None:
            native.safe_close_env(env, clear_cache=True)


if __name__ == "__main__":
    main()
