"""Bounded DSW integration check; not formal timings or single-GPU DLC proof."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", default=None)
    parser.add_argument("--seed-start", type=int, default=7)
    parser.add_argument("--render-affinity", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project / "scripts"))
    from dlc_robotwin import runtime_environment
    from dlc_adaptive import port_free, wait_ready
    config = {"gate_source": "/mnt/oss/users/zyh/releases/jev-adaptive-20261016/third_party/decider"}
    scratch = Path(tempfile.mkdtemp(prefix="robotwin2-model-check-", dir="/tmp"))
    env = runtime_environment(config, project, scratch)
    if args.render_affinity:
        from dlc_robotwin_scale import visible_devices
        device = visible_devices()[0]
        env.update(ROBOTWIN_RENDER_DEVICE="cuda:0", ROBOTWIN_EXPECTED_PCI_BUS_ID=device["pci_bus_id"])
    base = Path("/tmp/phase2-bootstrap")
    lock = json.loads((project / "deployment/adaptive/model-lock.json").read_text())
    children, logs = [], []
    print("DSW integration output: " + str(scratch), flush=True)
    print("Existing services untouched. DSW uses GPU0 policy/sim + GPU1 gate; this is NOT a single-GPU latency result.", flush=True)
    try:
        servers = [
            ("pi05", 8025, str(base / "openpi/.venv/bin/python"), "0", [str(project / "scripts/serve_robotwin_pi05.py"),
                "--model", "/mnt/data/share/checkpoints/pi05-robotwin2/weights/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999", "--port", "8025"]),
            ("gate", 8026, str(base / "venvs/vlm/bin/python"), "1", [str(project / "scripts/serve_decider_vision.py"),
                "--model", "/mnt/data/share/checkpoints/Mapika/decider-2b-vision", "--revision", lock["revision"],
                "--code-revision", lock["code_revision"], "--port", "8026"])]
        for name, port, python, gpu, command in servers:
            port_free(port)
            log_path = scratch / f"{name}.log"
            log = log_path.open("x")
            logs.append(log)
            child = subprocess.Popen([python, *command], env={**env, "CUDA_VISIBLE_DEVICES": gpu},
                                     cwd=project, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(child)
            def ready(port=port):
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                    return json.load(response)["ready"]
            wait_ready(child, ready, 900, name=name, log_path=log_path)
        command = [str(base / "venvs/phase2/bin/python"), "-m", "embodied_jev.robotwin_compare", "--output", str(scratch / "evaluation"),
                   "--worker-python", "/tmp/robotwin2-runtime/sim/bin/python", "--tasks", "open_microwave",
                   "--seeds-per-task", "1", "--seed-budget", "5", "--max-steps", "40", "--warmup", "--require-gate-success"]
        command.extend(["--seed-start", str(args.seed_start)])
        if args.modes:
            command.extend(["--modes", *args.modes, "--compact-report", "--stable-case-order"])
        subprocess.run(command, env=env, cwd=project, check=True)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
