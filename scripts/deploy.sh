#!/bin/bash
# Upload the project to the TeraCloud workspace over ssh (no rsync on the remote).
set -e
here="$(cd "$(dirname "$0")/.." && pwd)"
remote_host="${WFC_REMOTE_HOST:-teracloud1}"
remote_dir="${WFC_REMOTE_DIR:-wfc3d}"

tar cf - -C "$here" \
    --exclude=.git \
    --exclude=__pycache__ \
    --exclude='*.pyc' \
    --exclude=obj \
    --exclude='*.rawbinary' \
    --exclude='*.dump' \
    --exclude='*.elf' \
    --exclude='*.map' \
    --exclude='sw-kernel-lib/lib' \
    . | ssh "$remote_host" "mkdir -p ~/$remote_dir && tar xf - -C ~/$remote_dir"
echo "synced -> ~/$remote_dir"
