"""Select cuRobo's supported optimizer backend in the PRIVATE runtime only.

This does not change a robot controller, VLA action or task configuration. It is
used to diagnose Hopper compatibility of the expert planner's fused LBFGS kernel.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("shared", "separate", "torch"), required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    root = Path("/tmp/robotwin2-runtime")
    base = root / "sim/lib/python3.10/site-packages/curobo/content/configs/task"
    names = ("gradient_ik", "gradient_ik_autotune", "gradient_trajopt", "finetune_trajopt", "finetune_trajopt_slow", "gradient_mpc")
    if not args.execute:
        print(json.dumps({"writes": False, "backend": args.backend, "files": list(names)}))
        return
    import yaml
    backups = root / "lbfgs-config-backups"
    backups.mkdir(exist_ok=True)
    records = []
    for name in names:
        path = base / (name + ".yml")
        original = path.read_bytes()
        data = yaml.safe_load(original)
        if "lbfgs" not in data:
            raise ValueError("Unexpected CuRobo optimizer schema")
        backup = backups / path.name
        if not backup.exists():
            backup.write_bytes(original)
        data["lbfgs"]["use_cuda_kernel"] = args.backend != "torch"
        data["lbfgs"]["use_shared_buffers_kernel"] = args.backend == "shared"
        data["lbfgs"]["use_cuda_line_search_kernel"] = args.backend != "torch"
        data["lbfgs"]["use_cuda_update_best_kernel"] = args.backend != "torch"
        changed = yaml.safe_dump(data, sort_keys=False).encode()
        path.write_bytes(changed)
        records.append({"path": str(path.relative_to(root)),
                        "original_sha256": hashlib.sha256(backup.read_bytes()).hexdigest(),
                        "current_sha256": hashlib.sha256(changed).hexdigest()})
    report = {"backend": args.backend, "scope": "CuRobo environment/expert-planner optimizer only; all evaluation modes identical",
              "files": records}
    (root / "lbfgs-backend.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
