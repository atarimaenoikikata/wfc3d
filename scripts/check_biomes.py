#!/usr/bin/env python3
"""CPU-only checks for deterministic biome-blended density fields."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d import biomes as bm
from wfc3d import density as dn
from wfc3d import hierarchical as hw
from wfc3d import reference as rf
from wfc3d.tileset import get as get_tileset
from wfc3d.world import World


def main() -> int:
    fails = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        status = "ok  " if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{status}] {name}{suffix}", flush=True)
        if not ok:
            fails += 1

    t0 = time.perf_counter()
    kinds = sorted(dn.FIELDS)
    check("biomes exist for every density field",
          all(len(bm.biomes_for(k, {"solidity": 0.3})) >= 2 for k in kinds))
    check("biome variants preserve field kind (except mixed)",
          all(b.kind == k for k in kinds if k != "mixed"
              for b in bm.biomes_for(k, {"solidity": 0.3})))
    mixed_specs = bm.biomes_for("mixed", {"solidity": 0.3})
    check("mixed field contains multiple terrain families",
          len({b.kind for b in mixed_specs}) == len(bm.MIXED_KINDS)
          and set(bm.MIXED_KINDS) == {b.kind for b in mixed_specs})

    weights_ok = True
    for k in kinds:
        specs, ws = bm.biome_weights(k, 0, 0, 0, 1, 1, 1, seed=42,
                                     field_args={"solidity": 0.3})
        if len(ws) != len(specs):
            weights_ok = False
        for w in ws:
            if w.shape != (16, 16, 16) or not np.isfinite(w).all() \
                    or (w < 0).any() or (w > 1).any():
                weights_ok = False
        if not np.allclose(sum(ws), 1.0, atol=1e-9):
            weights_ok = False
    check("biome weights are non-negative, finite and sum to one", weights_ok)

    det = all(
        np.array_equal(
            dn.field(k, 3, -2, 5, seed=99, biomes=True, solidity=0.3),
            dn.field(k, 3, -2, 5, seed=99, biomes=True, solidity=0.3))
        for k in kinds)
    check("biome density deterministic per seed/coords", det)

    seed_diff = all(
        not np.array_equal(
            dn.field(k, 0, 0, 0, seed=1, biomes=True, solidity=0.3),
            dn.field(k, 0, 0, 0, seed=2, biomes=True, solidity=0.3))
        for k in kinds)
    check("biome density depends on world seed", seed_diff)

    off_ok = True
    for k in kinds:
        if k in dn.FORCED_BIOME_FIELDS:
            continue
        got = dn.field(k, 1, 0, -1, seed=7, biomes=False, solidity=0.3)
        fn = dn.FIELDS[k]
        want = np.asarray(fn(1, 0, -1, 1, 1, 1, solidity=0.3), np.float64)
        want = np.broadcast_to(want, (16, 16, 16))
        if not np.array_equal(got, want):
            off_ok = False
    check("biomes=False path is bit-identical to the original field", off_ok)

    forced_ok = all(
        np.array_equal(
            dn.field(k, 2, -1, 4, seed=9, biomes=False, solidity=0.3),
            dn.field(k, 2, -1, 4, seed=9, biomes=True, solidity=0.3))
        for k in dn.FORCED_BIOME_FIELDS)
    check("forced-biome fields ignore biomes=False", forced_ok)

    specs, ws = bm.biome_weights("mixed", -3, -1, -3, 6, 2, 6,
                                 seed=42, field_args={"solidity": 0.3})
    dom = np.argmax(np.stack(ws), axis=0)
    present = {specs[i].kind for i in np.unique(dom)}
    check("mixed field switches between several families across the world",
          len(present) >= 3, f"families={sorted(present)}")

    # Adjacent chunks must agree on their shared boundary (the map is evaluated
    # in world coordinates, not per chunk).
    seam_ok = True
    for k in kinds:
        a = dn.field(k, 0, 0, 0, seed=5, biomes=True, solidity=0.3)
        b = dn.field(k, 1, 0, 0, seed=5, biomes=True, solidity=0.3)
        # The base fields themselves can have a slope across the seam
        # (terrain relief); a biome blend must not add a jump on top of it.
        off_a = dn.field(k, 0, 0, 0, seed=5, solidity=0.3)
        off_b = dn.field(k, 1, 0, 0, seed=5, solidity=0.3)
        jump = np.abs(a[-1, :, :] - b[0, :, :]).max()
        base = np.abs(off_a[-1, :, :] - off_b[0, :, :]).max()
        if jump > base + 0.005:
            seam_ok = False
    check("biome density continuous across chunk boundaries", seam_ok)

    # Large / negative coordinates stay finite and deterministic.
    far = dn.field("caverns", -32768, 32767, -12345, seed=7, biomes=True,
                   solidity=0.3)
    check("biome density works at far negative/positive coordinates",
          bool(np.isfinite(far).all() and (far >= 0).all() and (far <= 1).all()))

    # Regional variation actually changes the field across the world.
    regions = [dn.field("terrain", cx, 0, 0, seed=11, biomes=True,
                        solidity=0.5).mean()
               for cx in range(-4, 5, 2)]
    check("biome regions vary across the world",
          float(max(regions) - min(regions)) > 0.02,
          f"means={[round(float(v), 2) for v in regions]}")

    # World.density and hierarchical.macro_density use the same blend.
    ts = get_tileset("caves")
    w_off = World(None, ts, seed=7, field="terrain",
                  field_args={"solidity": 0.5}, biomes=False)
    w_on = World(None, ts, seed=7, field="terrain",
                 field_args={"solidity": 0.5}, biomes=True)
    check("World.density off path equals original field",
          np.array_equal(w_off.density((2, -1, 3)),
                         dn.chunk_density(
                             dn.field("terrain", 2, -1, 3, solidity=0.5),
                             2, -1, 3, origin=(2, -1, 3))))
    check("World.density on path uses biomes",
          not np.array_equal(w_on.density((2, -1, 3)),
                             w_off.density((2, -1, 3))))
    md = hw.macro_density("terrain", 2, -1, 3, {"solidity": 0.5},
                          seed=7, biomes=True)
    vol = dn.field("terrain", 2, -1, 3, seed=7, biomes=True, solidity=0.5)
    expect = np.array([vol[mx * 4 + 2, my * 4 + 2, mz * 4 + 2]
                       for mx, my, mz in hw.MACRO_COORDS])
    check("hierarchical macro_density matches blended field",
          np.allclose(md, expect))

    # A biomes=True chunk solved by the CPU reference still satisfies all
    # adjacency constraints.
    world = {}
    density = w_on.density((0, 0, 0))
    tiles, _tol, _att = rf.run(ts, 0, 0, 0, 12345, world=world,
                               density=density, max_attempts=4)
    ok = (tiles != rf.UNSET).all() and not rf.check_chunk(ts, tiles)
    check("reference WFC with biome density has no violations", bool(ok))

    # The mixed field also works with biomes=False (it force-enables biomes).
    w_mixed = World(None, ts, seed=7, field="mixed",
                    field_args={"solidity": 0.3}, biomes=False)
    tiles_m, _tol_m, _att_m = rf.run(ts, 1, -1, 2, 54321,
                                     density=w_mixed.density((1, -1, 2)),
                                     max_attempts=4)
    ok_m = (tiles_m != rf.UNSET).all() and not rf.check_chunk(ts, tiles_m)
    check("reference WFC with mixed field (biomes=False) has no violations",
          bool(ok_m))

    print(f"OK ({time.perf_counter() - t0:.1f}s)" if not fails
          else f"FAILED ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
