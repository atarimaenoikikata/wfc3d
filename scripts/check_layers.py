"""Verify sparse LNH layers: hybrid parity, hardware CSG, extraction, load."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d.gpc import Kernel
from wfc3d.tileset import get as get_tileset
from wfc3d.layers import (
    LayeredWorld, S_BASE, S_TOP, S_CARVE, S_DETAIL, S_FINAL,
)
from wfc3d.world import chunks_around


def main() -> int:
    preset = sys.argv[1] if len(sys.argv) > 1 else "grove"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20260214
    ts = get_tileset(preset)
    k = Kernel(ROOT / "kernel")
    k.build()
    k.load()
    fails = 0
    try:
        k.init_tileset(ts)

        # 1. Hybrid grove/canopy must equal the existing WFC+canopy world.
        lw = LayeredWorld(k, ts, seed=seed, field="canopy",
                          mode="hybrid", use_wfc=True, use_canopy=True)
        c = (0, 0, 0)
        lw.generate_region([c])
        got = lw.voxels(c)
        ref = lw.wfc_world.voxels(c)
        same = bool(np.array_equal(got, ref))
        print(f"hybrid parity with WFC+canopy: identical={same} "
              f"({int((got != 0).sum())} voxels, final records={lw._found.get(c)})",
              flush=True)
        if not same:
            diff = np.argwhere(got != ref)
            print("  first diffs:", [(tuple(p), int(got[tuple(p)]), int(ref[tuple(p)]))
                                     for p in diff[:5]])
            fails += 1
        print("  emit:", lw.emit_counts, "csg:",
              [(s["name"], s["records"], s["cycles"]) for s in lw.csg_steps],
              flush=True)

        # 2. Primitives mode: hardware CSG vs a NumPy set-algebra reference.
        lp = LayeredWorld(k, ts, seed=seed, mode="primitives")
        lp.generate_region(chunks_around((0, 0, 0), 0))
        base = lp.layer_voxels(S_BASE, c)
        top = lp.layer_voxels(S_TOP, c)
        carve = lp.layer_voxels(S_CARVE, c)
        detail = lp.layer_voxels(S_DETAIL, c)
        final = lp.voxels(c)
        exp = np.where(top != 0, top, base)
        exp = np.where(carve != 0, 0, exp)
        exp = np.where(exp != 0, exp, detail)
        csg_ok = bool(np.array_equal(final, exp))
        print(f"primitives CSG reference match: identical={csg_ok} "
              f"(base={int((base!=0).sum())} top={int((top!=0).sum())} "
              f"carve={int((carve!=0).sum())} detail={int((detail!=0).sum())} "
              f"final={int((final!=0).sum())})", flush=True)
        if not csg_ok:
            fails += 1
        print("  emit:", lp.emit_counts, "csg:",
              [(s["name"], s["records"], s["cycles"]) for s in lp.csg_steps],
              flush=True)

        # 3. Host layer_load -> ordered extract round-trip.
        k.layer_clear(0)
        rng = np.random.default_rng(123)
        vox = np.where(rng.random((16, 16, 16)) < 0.2,
                       rng.integers(1, 9, (16, 16, 16), dtype=np.uint8), 0)
        vox = vox.astype(np.uint8)
        st, n = k.layer_load(S_BASE, 1, -2, 3, vox)
        st2, found, back = k.layer_extract(S_BASE, 1, -2, 3)
        rt_ok = st == 0 and st2 == 0 and n == int((vox != 0).sum()) and np.array_equal(vox, back)
        print(f"layer_load/extract round-trip: identical={rt_ok} "
              f"(loaded={n}, found={found})", flush=True)
        if not rt_ok:
            fails += 1

        # 4. Hardware AND/OR/NOT on host-provided layers.
        a = np.zeros((16, 16, 16), np.uint8); a[2:6, 2:6, 2:6] = 1
        b = np.zeros((16, 16, 16), np.uint8); b[4:8, 4:8, 4:8] = 2
        k.layer_clear(0)
        k.layer_load(S_BASE, 0, 0, 0, a)
        k.layer_load(S_DETAIL, 0, 0, 0, b)
        k.layer_csg(1, S_BASE, S_DETAIL, S_FINAL)          # OR
        _, _, or_vox = k.layer_extract(S_FINAL, 0, 0, 0)
        k.layer_csg(0, S_BASE, S_DETAIL, S_FINAL)          # AND
        _, _, and_vox = k.layer_extract(S_FINAL, 0, 0, 0)
        k.layer_csg(2, S_BASE, S_DETAIL, S_FINAL)          # NOT
        _, _, not_vox = k.layer_extract(S_FINAL, 0, 0, 0)
        or_ok = np.array_equal(or_vox, np.where(a != 0, a, b))
        and_ok = np.array_equal(and_vox, np.where((a != 0) & (b != 0), a, 0))
        not_ok = np.array_equal(not_vox, np.where((a != 0) & (b == 0), a, 0))
        print(f"hardware set algebra: OR={or_ok} AND={and_ok} NOT={not_ok}",
              flush=True)
        if not (or_ok and and_ok and not_ok):
            fails += 1

        print("layer counts:", lp.layer_counts(), flush=True)
        print("OK" if fails == 0 else f"{fails} failure(s)", flush=True)
        return 1 if fails else 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
