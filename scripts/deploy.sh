#!/bin/bash
# Push this git repository to the TeraCloud workspace over ssh.
set -e
here="$(cd "$(dirname "$0")/.." && pwd)"
remote_host="${WFC_REMOTE_HOST:-teracloud1}"
remote_dir="${WFC_REMOTE_DIR:-wfc3d}"
branch="$(git -C "$here" rev-parse --abbrev-ref HEAD)"

# Prepare the remote as a non-bare repo that accepts pushes into its
# checked-out branch (updates the working tree in place).
ssh "$remote_host" "set -e
mkdir -p '$remote_dir'
if [ ! -d '$remote_dir/.git' ]; then
    git init -q -b '$branch' '$remote_dir'
fi
git -C '$remote_dir' config receive.denyCurrentBranch updateInstead"

git -C "$here" push "$remote_host:$remote_dir" "$branch:$branch"
echo "pushed $branch -> $remote_host:~/$remote_dir"
