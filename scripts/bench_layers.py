"""Benchmark sparse LNH layers: emission, hardware CSG, extraction.

    python3 scripts/bench_layers.py [primitives|hybrid] [max_radius]

Needs a free GPC.  Cycle counts come from the kernel TSC; wall times include
host<->GPC message queue traffic.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d.gpc import Kernel
from wfc3d.tileset import get as get_tileset
from wfc3d.layers import LayeredWorld
from wfc3d.world import chunks_around


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "primitives"
    max_radius = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    preset = "grove" if mode == "hybrid" else "grove"
    ts = get_tileset(preset)
    k = Kernel(ROOT / "kernel")
    k.build()
    k.load()
    try:
        k.init_tileset(ts)
        for radius in range(0, max_radius + 1):
            coords = chunks_around((0, 0, 0), radius)
            lw = LayeredWorld(k, ts, seed=20260214, field="plateaus", mode=mode,
                              use_wfc=(mode == "hybrid"),
                              use_canopy=(mode == "hybrid"))
            t0 = time.perf_counter()
            lw.generate_region(coords)
            gen_dt = time.perf_counter() - t0
            t1 = time.perf_counter()
            total_found = 0
            for c in coords:
                vox = lw.voxels(c)
                total_found += int((vox != 0).sum())
            ext_dt = time.perf_counter() - t1
            print(f"[{mode}] r={radius}: chunks={len(coords)} "
                  f"records={total_found} gen={gen_dt*1e3:.0f} ms "
                  f"extract={ext_dt*1e3:.0f} ms", flush=True)
            print(f"  emit={lw.emit_counts} stats={lw.stats}", flush=True)
            for s in lw.csg_steps:
                print(f"  csg {s['name']:14s} records={s['records']:>7d} "
                      f"cycles={s['cycles']:>10d} "
                      f"({s['cycles']/145e6*1e3:.2f} ms @145MHz)", flush=True)
            if lw.prune_stats:
                p = lw.prune_stats
                print(f"  prune: total={p['total']} kept={p['kept']} "
                      f"pruned={p['pruned']} seeds={p['seeds']} "
                      f"cycles={p['cycles']} "
                      f"({p['cycles']/145e6*1e3:.2f} ms @145MHz) "
                      f"searches={p['searches']} inserts={p['inserts']}",
                      flush=True)
            print("  counts:", lw.layer_counts(), flush=True)
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
