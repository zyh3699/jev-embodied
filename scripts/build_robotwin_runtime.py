"""Build a private, fixed-path RoboTwin runtime. No global package installation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path("/tmp/robotwin2-runtime")
STAGING = Path("/tmp/robotwin2-preparation-20261019")
UV = "/mnt/oss/users/zyh/tools/uv-0.12.5-linux-x86_64/uv"
CUDA = {
    "cuda_nvcc": ("12.1.105", "0b85f7eee17788abbd170b0b493c74ce2e9fd5a9604461b99c2c378165e1083b"),
    "cuda_cudart": ("12.1.105", "6096ec878c8c443258d39c6e9cf2decef127f8aa8da594fdc5a336d047ab6bd9"),
    "cuda_cccl": ("12.1.109", "b84ef3ec3dc1b4891267be25846f0c3ed7f9fa84154d59eba805402b86991baa"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def unpack(archive, destination):
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise ValueError("Unsafe source archive path")
            tarfile.data_filter(member, str(destination))
        stream.extractall(destination, filter="data")


def environment():
    env = dict(os.environ)
    for key, folder in (("UV_CACHE_DIR", "uv-cache"), ("XDG_CACHE_HOME", "cache"),
                        ("CUDA_CACHE_PATH", "cuda-cache"), ("TORCH_EXTENSIONS_DIR", "extensions"),
                        ("TMPDIR", "tmp")):
        env[key] = str(RUNTIME / folder)
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_HOME=str(RUNTIME / "cuda"),
               CC="/usr/bin/gcc", CXX="/usr/bin/g++",
               MAX_JOBS="2", TORCH_CUDA_ARCH_LIST="9.0", SETUPTOOLS_SCM_PRETEND_VERSION="0.7.8",
               PATH=str(RUNTIME / "sim/bin") + ":" + str(RUNTIME / "cuda/bin") + ":" + env["PATH"])
    return env


def command(args, *, cwd=None):
    print(json.dumps({"command": [str(x) for x in args], "cwd": str(cwd) if cwd else None}), flush=True)
    subprocess.run([str(x) for x in args], env=environment(), cwd=cwd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("base", "dependencies", "curobo", "freeze"), required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not args.execute:
        print(json.dumps({"writes": False, "phase": args.phase, "root": str(RUNTIME)}))
        return
    if args.phase == "base":
        if RUNTIME.exists() or RUNTIME.is_symlink():
            raise ValueError("Existing runtime root: do not overwrite it")
        RUNTIME.mkdir()
        for name in ("tmp", "downloads", "python", "cuda", "sources"):
            (RUNTIME / name).mkdir()
        archive = STAGING / "python310.tar.gz"
        if digest(archive) != "807bb6746dd8b7a347fe833ee1cc2543457e5c2c98059dc454600468ee7cae7b":
            raise ValueError("Standalone Python archive hash mismatch")
        unpack(archive, RUNTIME / "python")
        command([UV, "venv", "--python", RUNTIME / "python/python/bin/python3.10", RUNTIME / "sim"])
        for component, (version, expected) in CUDA.items():
            name = f"{component}-linux-x86_64-{version}-archive"
            target = RUNTIME / "downloads" / (name + ".tar.xz")
            url = f"https://developer.download.nvidia.com/compute/cuda/redist/{component}/linux-x86_64/{name}.tar.xz"
            with urlopen(url, timeout=90) as response, target.open("xb") as writer:
                shutil.copyfileobj(response, writer, 1024**2)
            if digest(target) != expected:
                raise ValueError("CUDA component hash mismatch: " + component)
            unpack(target, RUNTIME / "downloads")
            shutil.copytree(RUNTIME / "downloads" / name, RUNTIME / "cuda", dirs_exist_ok=True, symlinks=True)
        (RUNTIME / "build-state.json").write_text(json.dumps({"base": True, "runtime_root": str(RUNTIME)}))
    else:
        if not (RUNTIME / "build-state.json").is_file():
            raise ValueError("Missing private runtime identity")
        python = RUNTIME / "sim/bin/python"
        if args.phase == "dependencies":
            command([UV, "pip", "compile", ROOT / "deployment/robotwin2/sim-requirements.in", "--quiet", "--python", python,
                     "--index-url", "https://mirrors.aliyun.com/pypi/simple/", "--generate-hashes", "-o", RUNTIME / "sim-requirements.lock"])
            command([UV, "pip", "sync", RUNTIME / "sim-requirements.lock", "--python", python,
                     "--index-url", "https://mirrors.aliyun.com/pypi/simple/", "--require-hashes",
                     "--build-constraint", ROOT / "deployment/robotwin2/sim-build-constraints.in"])
        elif args.phase == "curobo":
            archive = STAGING / "curobo-v078.tar.gz"
            if digest(archive) != "2d3e9e795494c914c64ded090545cfd4d1108944e91a00495b5c0d968587626f":
                raise ValueError("CuRobo source archive hash mismatch")
            unpack(archive, RUNTIME / "sources")
            source = RUNTIME / "sources/curobo-d64c4b005459db10c5dd867d8b30a87d5bda9bdb"
            command([UV, "pip", "install", "--python", python, "--no-build-isolation", "--no-deps", source], cwd=source)
        else:
            libraries = RUNTIME / "sim/lib/python3.10/site-packages"
            patches = []
            for relative, before, after in (
                ("mplib/planner.py", "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:",
                 "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:"),
                ("sapien/wrapper/urdf_loader.py", 'open(urdf_file, "r")', 'open(urdf_file, "r", encoding="utf-8")'),
            ):
                path = libraries / relative
                original = path.read_text()
                if original.count(before) != 1:
                    raise ValueError("Unexpected upstream installer patch context: " + relative)
                old_hash = digest(path)
                path.write_text(original.replace(before, after))
                patches.append({"path": relative, "before_sha256": old_hash, "after_sha256": digest(path),
                                "source": "RoboTwin pinned scripts/_install.sh"})
            graphics = RUNTIME / "graphics"
            graphics.mkdir()
            shutil.copytree(Path("/tmp/robotwin2-render-probe-20261019/loader"), graphics / "loader", symlinks=True)
            shutil.copyfile(ROOT / "deployment/robotwin2/nvidia_icd.json", graphics / "nvidia_icd.json")
            shutil.copyfile(libraries / "sapien/vulkan_library/10_nvidia.json", graphics / "10_nvidia.json")
            (RUNTIME / "installer-patches.json").write_text(json.dumps(patches, indent=2))
            result = subprocess.check_output([str(python), "-c", "import importlib.metadata as m,json,sys;print(json.dumps({'python':sys.version,'packages':{d.metadata['Name']:d.version for d in m.distributions() if d.metadata['Name']}}))"], env=environment(), text=True)
            (RUNTIME / "installed.json").write_text(result)
            (RUNTIME / "build-state.json").write_text(json.dumps({"base": True, "runtime_root": str(RUNTIME),
                "build_complete": True, "gpu_validated": False, "runtime_id": "robotwin2-sim-cu121-20261019-v1",
                "dependency_lock_sha256": digest(RUNTIME / "sim-requirements.lock"), "cuda_components": CUDA}))


if __name__ == "__main__":
    main()
