#!/usr/bin/env bash
# Run only in a new DLC container. Does not modify the live DSW runtime.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

project=/mnt/oss/users/zyh/releases/jev-adaptive-20261016
uv_source=/mnt/oss/users/zyh/tools/uv-0.12.5-linux-x86_64/uv
uv_sha256=b65f23a420c4acc96427efb30e5ed9bc0f7e25d2d712000f6ede77c1a0de5f46

if [[ -e /tmp/phase2-bootstrap || -L /tmp/phase2-bootstrap ]]; then
    echo 'STOP: runtime already exists. Use a NEW DLC task; do not delete the DSW runtime.' >&2
    exit 2
fi

# Copy the pinned tool off OSS before execution; never install into /usr/local.
tool_tmp=$(mktemp -d /tmp/adaptive-cu121-tools.XXXXXX)
cp -- "$uv_source" "$tool_tmp/uv"
printf '%s  %s\n' "$uv_sha256" "$tool_tmp/uv" | sha256sum --check --status
chmod u+x "$tool_tmp/uv"
"$tool_tmp/uv" --version

log_root=/mnt/oss/users/zyh/experiments/adaptive-vla
mkdir -p -- "$log_root"
build_log=$(mktemp -d "$log_root/runtime-build-cu121-$(date -u +%Y%m%dT%H%M%S)-XXXXXX")
echo "Build log: $build_log/build.log"
echo 'This builds an unvalidated candidate; GPU checks and model smoke are separate tasks.'
python3 -u "$project/scripts/build_dlc_compatible_runtime.py" \
    --config "$project/deployment/adaptive/job.json" \
    --lock "$project/deployment/adaptive/runtime-lock-cu12.json" \
    --uv "$tool_tmp/uv" --execute --allow-downloads 2>&1 | tee "$build_log/build.log"
