#!/usr/bin/env bash
# Run scripts/bench_generators.py against the gpc-emu shim (no real GPC).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
libdir="$root/gpc-emu/target/release"

if [ ! -f "$libdir/liblnh64.so" ]; then
    echo "building gpc-emu shim..." >&2
    make -C "$root/gpc-emu" shim >&2
fi

export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 "$root/scripts/bench_generators.py" --no-build --label emu "$@"
