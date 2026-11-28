#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-/agent/dv-root}"
sudo mkdir -p "$ROOT/proc" "$ROOT/sys" "$ROOT/dev"
# Mount proc
mountpoint -q "$ROOT/proc" || \
    sudo mount -t proc proc "$ROOT/proc"
# Mount sys
mountpoint -q "$ROOT/sys" || \
    sudo mount --rbind /sys "$ROOT/sys"
sudo mount --make-rslave "$ROOT/sys"
# Mount dev
mountpoint -q "$ROOT/dev" || \
    sudo mount --rbind /dev "$ROOT/dev"
sudo mount --make-rslave "$ROOT/dev"
echo "DeepVariant rootfs mounts are ready: $ROOT"