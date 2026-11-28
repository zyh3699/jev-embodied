"""Local stdlib HTTP transport around the frozen upstream RoboTwin policy."""
import argparse
import dataclasses
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import inspect
import json
from pathlib import Path
import time


ALLOWED_NUM_STEPS = (5, 10)
NATIVE_HORIZON = 50
NATIVE_DIMENSION = 14


def validate_num_steps(value=10):
    if type(value) is not int or value not in ALLOWED_NUM_STEPS:
        raise ValueError("num_steps must be the integer 5 or 10 (flow solver iterations, not action horizon)")
    return value


def block_until_ready(value):
    """Finish returned device work before recording a completed inference time."""
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif isinstance(value, dict):
        for item in value.values():
            block_until_ready(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            block_until_ready(item)


class FlowStepPolicy:
    """One pinned OpenPI policy; pass per-call steps through its real sampler kwargs.

    XPolicyLab fa431ecd's Policy.infer accepts noise, not num_steps. It copies
    _sample_kwargs into the JIT sampler invocation. Never reload/copy weights or
    silently retry the fixed-step API if this pinned contract is unavailable.
    The HTTPServer below is single-threaded; this adapter must not be shared by
    concurrent inference workers without a lock around the entire call.
    """

    def __init__(self, policy, scalar_type=int):
        if not isinstance(getattr(policy, "_sample_kwargs", None), dict):
            raise TypeError("Pinned OpenPI Policy._sample_kwargs dictionary is required")
        sampler = getattr(policy, "_sample_actions", None)
        if not callable(sampler) or "num_steps" not in inspect.signature(sampler).parameters:
            raise TypeError("Upstream sampler must explicitly support num_steps")
        self.policy, self.scalar_type = policy, scalar_type

    def infer(self, observation, *, noise, num_steps=10):
        count = validate_num_steps(num_steps)
        previous = self.policy._sample_kwargs
        # Always use one explicit scalar dtype, including the default ten-step
        # route. Changing the scalar value need not change the JAX input tree.
        self.policy._sample_kwargs = {**previous, "num_steps": self.scalar_type(count)}
        try:
            result = self.policy.infer(observation, noise=noise)
            block_until_ready(result)
            return result
        finally:
            self.policy._sample_kwargs = previous


def create_handler(infer_request, metadata):
    """Small injectable stdlib transport; inference dependencies stay in main."""
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, value, status=200):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send_json(metadata if self.path == "/health" else {"error": "not found"}, 200 if self.path == "/health" else 404)

        def do_POST(self):
            try:
                if self.path != "/infer":
                    raise ValueError("Unknown route")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 12_000_000:
                    raise ValueError("Invalid request size")
                observation = json.loads(self.rfile.read(length))
                if not isinstance(observation, dict):
                    raise ValueError("Expected an observation object")
                count = validate_num_steps(observation.get("num_steps", 10))
                self.send_json(infer_request(observation, count))
            except (ValueError, TypeError, KeyError) as exc:
                self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 422)
            except Exception as exc:
                self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def log_message(self, *unused):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8025)
    args = parser.parse_args()
    import numpy as np
    from PIL import Image
    from openpi.training import config as config_module
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from XPolicyLab.policy.Pi_05.model import encode_obs
    from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state
    from embodied_jev.robotwin_protocol import CAMERAS, image_bytes, action_chunk

    # Same upstream Aloha model/input/output transforms, but use THIS checkpoint's
    # asset identity. No RoboDojo normalization, language model or robot controller.
    base = config_module.get_config("pi05_base_aloha_full_sim_arx-x5_seed_0")
    asset_id = "RoboTwin_lerobot_v30"
    data = dataclasses.replace(base.data, repo_id=asset_id,
                              assets=config_module.AssetsConfig(assets_dir=str(args.model / "assets"), asset_id=asset_id))
    config = dataclasses.replace(base, name="pi05_robotwin2_frozen", data=data)
    stats = normalize.load(args.model / "assets" / asset_id)
    info = get_robot_action_dim_info("aloha_agilex")
    dimension = sum(info["arm_dim"]) + sum(info["ee_dim"])
    if dimension != NATIVE_DIMENSION:
        raise ValueError("Expected the frozen Aloha AgileX 14-dimensional action contract")
    if config.model.action_horizon != NATIVE_HORIZON:
        raise ValueError("Expected the frozen checkpoint's native 50-step action horizon")
    policy = policy_config.create_trained_policy(config, args.model, norm_stats=stats,
                                               sample_kwargs={"num_steps": np.int32(10)})
    flow_policy = FlowStepPolicy(policy, scalar_type=np.int32)
    metadata = {"ready": True, "model": str(args.model), "asset_id": asset_id,
                "dimension": dimension, "robot_info": info, "native_horizon": config.model.action_horizon,
                "model_internal_dimension": config.model.action_dim, "sampler_steps": 10,
                "allowed_num_steps": list(ALLOWED_NUM_STEPS), "default_num_steps": 10,
                "horizon": NATIVE_HORIZON, "num_steps_unit": "flow solver iterations",
                "sampling_api": "Policy._sample_kwargs -> Pi0.sample_actions(num_steps)",
                "action_contract": "official Aloha joint/gripper outputs, unchanged",
                "checkpoint_step": args.model.name}

    def infer_request(obs, num_steps):
        images = {key: np.asarray(Image.open(io.BytesIO(image_bytes(obs["images"][key]))).convert("RGB")).transpose(2, 0, 1) for key in CAMERAS}
        encoded = encode_obs({"images": images, "state": np.asarray(obs["state"], dtype=np.float32), "instruction": obs["prompt"]}, "joint", info)
        started = time.perf_counter()
        seed = obs.get("sampling_seed", 0)
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("Invalid sampling seed")
        noise = np.random.default_rng(seed).standard_normal(
            (config.model.action_horizon, config.model.action_dim), dtype=np.float32)
        raw = flow_policy.infer(encoded, noise=noise, num_steps=num_steps)["actions"]
        # Prove equivalence to upstream Model.get_action's unpacking,
        # then official control packing, without clipping or rounding.
        packed = np.stack([pack_robot_state({"state": row}, "joint", info)
                           for row in unpack_robot_state(raw, "joint", info)])
        if not np.array_equal(raw, packed):
            raise ValueError("Native action roundtrip changed values")
        actions = action_chunk(packed, dimension)
        if len(actions) != NATIVE_HORIZON:
            raise ValueError("Flow solver steps must not change the native 50-action horizon")
        return {"actions": actions, "num_steps": num_steps, "horizon": len(actions),
                "model_seconds": time.perf_counter() - started}

    HTTPServer(("127.0.0.1", args.port), create_handler(infer_request, metadata)).serve_forever()


if __name__ == "__main__":
    main()
