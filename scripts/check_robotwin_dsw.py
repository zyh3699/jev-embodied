"""Bounded real reset/step probe, not a benchmark success-rate experiment."""
import json
import os
from pathlib import Path
import sys
import tempfile


def main():
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project / "scripts"))
    from dlc_robotwin import runtime_environment
    scratch = Path(tempfile.mkdtemp(prefix="robotwin2-dsw-check-", dir="/tmp"))
    config = {"gate_source": "/mnt/oss/users/zyh/releases/jev-adaptive-20261016/third_party/decider"}
    os.environ.update(runtime_environment(config, project, scratch))
    from embodied_jev.evaluation import Worker
    print("Check output: " + str(scratch), flush=True)
    record = {"scope": "DSW real scene initialization and one hold action, no VLA, no scored episode"}
    env = Worker("/tmp/robotwin2-runtime/sim/bin/python", scratch / "worker.log",
                 script=project / "src/embodied_jev/robotwin_worker.py")
    try:
        case = {"task": "open_microwave", "seed": 7, "prompt": "open the microwave"}
        result = env.request({"command": "reset", "case": case}, timeout=600)
        record["reset"] = {k: v for k, v in result.items() if k != "observation"}
        record["cameras"] = list(result["observation"]["images"])
        record["state"] = result["observation"]["state"]
        result = env.request({"command": "step", "action": record["state"], "capture": True}, timeout=180)
        record["step"] = {k: v for k, v in result.items() if k != "observation"}
        record["ok"] = True
    except Exception as exc:
        record.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        print((scratch / "worker.log").read_text()[-12000:], file=sys.stderr)
    finally:
        env.close()
        (scratch / "report.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record, indent=2), flush=True)
    if not record["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
