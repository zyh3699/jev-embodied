"""Tiny SAPIEN raster-render probe; not a RoboTwin task or success evaluation."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import traceback


def render_probe():
    import numpy as np
    import sapien.core as sapien
    from embodied_jev.robotwin_device import configure_render_device
    selected = configure_render_device()

    # This is deliberately a tiny image with no robot, policy or ray-tracing
    # requirement. It tests whether the actual GPU graphics path can render.
    engine = sapien.Engine()
    renderer = sapien.SapienRenderer(offscreen_only=True, device="cuda:0")
    engine.set_renderer(renderer)
    scene = engine.create_scene()
    scene.set_timestep(1 / 60)
    scene.set_ambient_light([0.8, 0.8, 0.8])
    scene.add_directional_light([1, 0, -1], [0.5, 0.5, 0.5])
    scene.add_ground(0)
    material = renderer.create_material()
    material.set_base_color([0.9, 0.1, 0.1, 1.0])
    builder = scene.create_actor_builder()
    builder.add_box_visual(half_size=[0.15, 0.15, 0.15], material=material)
    actor = builder.build_static(name="probe-box")
    actor.set_pose(sapien.Pose([0, 0, 0.5]))
    camera = scene.add_camera(name="probe", width=64, height=64, fovy=1.0, near=0.1, far=10)
    camera.set_pose(sapien.Pose([2, 0, 0.5], [0, 0, 0, 1]))
    scene.step()
    scene.update_render()
    camera.take_picture()
    color = np.asarray(camera.get_picture("Color"))
    if color.shape != (64, 64, 4) or not np.isfinite(color).all():
        raise ValueError(f"Invalid render output: {color.shape}")
    # A uniformly black/constant image is not evidence that a scene rendered.
    if float(color[..., :3].std()) < 0.001:
        raise ValueError("Constant/blank render output")
    return {"shape": list(color.shape), "rgb_std": float(color[..., :3].std()), "selected_device": selected,
            "rgb_min": float(color[..., :3].min()), "rgb_max": float(color[..., :3].max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "vk_icd_filenames": os.environ.get("VK_ICD_FILENAMES"),
              "nvidia_driver_capabilities": os.environ.get("NVIDIA_DRIVER_CAPABILITIES"),
              "render_requested": args.render, "render_ok": False,
              "full_robotwin_task_verified": False, "experiment_executed": False}
    try:
        ctypes.CDLL("libvulkan.so.1")
        report["vulkan_loader_found"] = True
        if args.render:
            report["render"] = render_probe()
            report["render_ok"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    print(json.dumps(report, indent=2), flush=True)
    if args.report:
        if args.report.exists():
            raise ValueError("Refusing to overwrite an existing probe report")
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    if not report.get("vulkan_loader_found") or (args.render and not report["render_ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
