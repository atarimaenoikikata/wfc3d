#!/usr/bin/env python3
"""CPU-only checks for the hierarchical WFC prototype (macro + fine, Morton keys)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d import morton, reference as rf
from wfc3d import hierarchical as hw
from wfc3d.samples import SAMPLE_BUILDERS
from wfc3d.tileset import socket as fine_socket


def explicit_macro_socket(bits: int, direction: int) -> int:
    """Slow direct implementation of the documented macro face bit layout."""
    axis = direction // 2
    value = 3 if direction % 2 == 0 else 0
    out = 0
    for x in range(4):
        for y in range(4):
            for z in range(4):
                if axis == 0 and x != value:
                    continue
                if axis == 1 and y != value:
                    continue
                if axis == 2 and z != value:
                    continue
                if not ((bits >> (x * 16 + y * 4 + z)) & 1):
                    continue
                if axis == 0:
                    sy, ly = divmod(y, 2)
                    sz, lz = divmod(z, 2)
                    pos = sy * 8 + sz * 4 + ly * 2 + lz
                elif axis == 1:
                    sx, lx = divmod(x, 2)
                    sz, lz = divmod(z, 2)
                    pos = sx * 8 + sz * 4 + lx * 2 + lz
                else:
                    sx, lx = divmod(x, 2)
                    sy, ly = divmod(y, 2)
                    pos = sx * 8 + sy * 4 + lx * 2 + ly
                out |= 1 << pos
    return out


def main(argv=None) -> int:
    fails = 0
    t_start = time.perf_counter()

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        status = "ok  " if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{status}] {name}{suffix}", flush=True)
        if not ok:
            fails += 1

    # -- 1. macro sockets / quadrant ordering -------------------------------
    rng = np.random.default_rng(20261227)
    patterns = [0, hw.MACRO_BITS_SOLID] + [
        int.from_bytes(rng.bytes(8), "little") for _ in range(24)]
    sock_ok = True
    for bits in patterns:
        for d in range(6):
            if hw.macro_socket(bits, d) != explicit_macro_socket(bits, d):
                sock_ok = False
    check("macro_socket matches documented 16-bit face layout", sock_ok)

    # single voxel at (x=3, y=3, z=1) -> PX quadrant sy=1,sz=0 bit ly=1,lz=1
    one = 1 << (3 * 16 + 3 * 4 + 1)
    one_face = hw.macro_socket(one, 0)
    check("macro quadrant example",
          one_face == (1 << (4 * (1 * 2 + 0) + (1 * 2 + 1)))
          and hw.macro_socket(one, 1) == 0
          and hw.boundary_socket(one_face, 1, 1, 0, 0) == 0b1000
          and hw.boundary_socket(one_face, 1, 0, 0, 0) == 0)

    boundary_ok = True
    for bits in patterns:
        for sx in (0, 1):
            for sy in (0, 1):
                for sz in (0, 1):
                    sub = hw.macro_subblock_bits(bits, sx, sy, sz)
                    for d in range(6):
                        axis = d // 2
                        sub_coord = (sx, sy, sz)[axis]
                        on_boundary = ((d % 2 == 0 and sub_coord == 1)
                                       or (d % 2 == 1 and sub_coord == 0))
                        face = hw.macro_socket(bits, d)
                        got = hw.boundary_socket(face, sx, sy, sz, d)
                        if on_boundary and got != fine_socket(sub, d):
                            boundary_ok = False
    check("macro quadrant socket == fine socket on macro-boundary faces",
          boundary_ok)

    # -- 2. macro tileset construction / compat / sub-buckets ---------------
    sample = SAMPLE_BUILDERS["caves"]()
    counts = hw.sample_macro_patterns(sample)
    check("macro sample patterns include trivial air/solid",
          0 in counts and hw.MACRO_BITS_SOLID in counts and len(counts) > 2)

    mts1 = hw.from_sample(sample, limit=62)
    mts2 = hw.from_sample(sample, limit=62)
    same_tiles = (mts1.n == mts2.n
                  and [t.name for t in mts1.tiles] == [t.name for t in mts2.tiles]
                  and [t.bits for t in mts1.tiles] == [t.bits for t in mts2.tiles]
                  and np.array_equal(mts1.priors, mts2.priors)
                  and np.array_equal(mts1.compat, mts2.compat))
    check("macro from_sample deterministic and <=64 tiles",
          same_tiles and 2 <= mts1.n <= 64)

    # non-trivial tiles sorted by frequency descending (base_weights)
    nontriv = [float(w) for t, w in zip(mts1.tiles, mts1.base_weights)
               if t.name.startswith("p")]
    check("macro pattern ordering frequency-descending",
          all(nontriv[i] >= nontriv[i + 1] for i in range(len(nontriv) - 1)))

    compat_ok = True
    for d in range(6):
        for t in range(mts1.n):
            want = 0
            for u in range(mts1.n):
                if int(mts1.macro_face[d, t]) == int(mts1.macro_face[d ^ 1, u]):
                    want |= 1 << u
            if int(mts1.compat[d, t]) != want:
                compat_ok = False
    check("macro compat exact 16-bit socket equality", compat_ok)

    # synthetic sub-block bucket ordering
    def make_sub_bits(sx, sy, sz, solid):
        out = 0
        idx = 0
        for lx in (0, 1):
            for ly in (0, 1):
                for lz in (0, 1):
                    if idx < solid:
                        x, y, z = 2 * sx + lx, 2 * sy + ly, 2 * sz + lz
                        out |= 1 << (x * 16 + y * 4 + z)
                    idx += 1
        return out

    sub_tile = hw.MacroTile(
        "sub", make_sub_bits(1, 0, 1, 8) | make_sub_bits(0, 1, 1, 4))
    sub_ts = hw.MacroTileset([sub_tile], [1.0])
    sb = sub_ts.sub_buckets[0]
    check("macro sub_buckets ordering and fill mapping",
          len(sb) == 8
          and sb[(1 << 2) | (0 << 1) | 1] == 15
          and sb[(0 << 2) | (1 << 1) | 1] == 8
          and sum(1 for v in sb if v == 0) == 6
          and len(sub_tile.materials) == 64)

    # -- 3. Morton key layout / chunk range / negative coordinates ----------
    chunks = [(0, 0, 0), (1, 0, 0), (-1, 2, -3), (1, -1, 0), (-2, -2, -2)]
    morton_ok = True
    for c in chunks:
        cx, cy, cz = c
        base, end = hw.chunk_key_range(*c)
        if base != morton.chunk_base(*c) or end != base + 0x1000:
            morton_ok = False
        fkeys = hw.fine_chunk_keys(*c)
        mkeys = hw.macro_chunk_keys(*c)
        if len(fkeys) != 512 or len(set(fkeys)) != 512:
            morton_ok = False
        if len(mkeys) != 64 or len(set(mkeys)) != 64:
            morton_ok = False
        for i, k in enumerate(fkeys):
            x, y, z = (i >> 6), (i >> 3) & 7, i & 7
            if not (base <= k < end) or not hw.in_chunk_range(k, *c):
                morton_ok = False
            if hw.decode_fine_cell_local(k, *c) != (x, y, z):
                morton_ok = False
            wx, wy, wz = hw.decode_fine_cell_key(k)
            if (wx, wy, wz) != (cx * 8 + x, cy * 8 + y, cz * 8 + z):
                morton_ok = False
            if k != hw.fine_cell_key(wx, wy, wz):
                morton_ok = False
            vx, vy, vz = morton.decode_voxel_key(k)
            if (vx & 1) or (vy & 1) or (vz & 1):
                morton_ok = False
        for i, k in enumerate(mkeys):
            mx, my, mz = (i >> 4), (i >> 2) & 3, i & 3
            if not (base <= k < end) or not hw.in_chunk_range(k, *c):
                morton_ok = False
            if hw.decode_macro_cell_local(k, *c) != (mx, my, mz):
                morton_ok = False
            wx, wy, wz = hw.decode_macro_cell_key(k)
            if (wx, wy, wz) != (cx * 4 + mx, cy * 4 + my, cz * 4 + mz):
                morton_ok = False
            if k != hw.macro_cell_key(wx, wy, wz):
                morton_ok = False
            vx, vy, vz = morton.decode_voxel_key(k)
            if vx % 4 or vy % 4 or vz % 4:
                morton_ok = False
        if hw.keys_in_chunk_range(fkeys, *c) != fkeys:
            morton_ok = False
        if hw.keys_in_chunk_range(mkeys, *c) != mkeys:
            morton_ok = False
    # ranges of adjacent chunks are disjoint
    r0 = hw.chunk_key_range(0, 0, 0)
    r1 = hw.chunk_key_range(1, 0, 0)
    morton_ok = morton_ok and (r0[1] <= r1[0] or r1[1] <= r0[0])
    check("Morton fine/macro keys, chunk range, negative coords roundtrip",
          morton_ok)

    def raises_value_error(fn) -> bool:
        try:
            fn()
        except ValueError:
            return True
        except Exception:
            return False
        return False

    # pick a fine-only cell key (not a multiple-of-4 macro voxel)
    fine_only = hw.fine_cell_key_local(0, 0, 0, 1, 0, 0)
    check("Morton decode rejects wrong cell class",
          raises_value_error(lambda: hw.decode_macro_cell_key(fine_only))
          and raises_value_error(
              lambda: hw.decode_fine_cell_local(
                  hw.fine_cell_key_local(0, 0, 0, 0, 0, 0), 1, 0, 0)))

    # -- 4. macro density / word packing ------------------------------------
    md = hw.macro_density("uniform", 0, 0, 0, {"solidity": 0.5})
    words = hw.macro_density_words(md)
    buckets = hw.macro_buckets_from_words(words)
    expected_buckets = np.clip(np.asarray(md) * 16.0, 0, 15).astype(np.int64)
    density_ok = (md.shape == (64,) and words.shape == (4,)
                  and np.array_equal(buckets, expected_buckets)
                  and np.all(md >= 0) and np.all(md <= 1)
                  and np.ptp(md) < 1e-12)
    for kind in ("caverns", "plateaus", "terrain"):
        v = hw.macro_density(kind, -1, 0, 2)
        density_ok = density_ok and v.shape == (64,) and np.all(v >= 0) and np.all(v <= 1)
    check("macro_density + 4-word bucket packing", density_ok)

    # -- 5. all presets build fine + macro tilesets -------------------------
    preset_ok = True
    for name in sorted(SAMPLE_BUILDERS):
        fts, mts = hw.learn_for_preset(name)
        if not (1 <= fts.n <= 64 and 1 <= mts.n <= 64):
            preset_ok = False
        if len(mts.sub_buckets) != mts.n or len(mts.sub_buckets[0]) != 8:
            preset_ok = False
    check("learn_for_preset works for all presets", preset_ok)

    # -- 6. determinism ------------------------------------------------------
    fine_ts, mts = hw.get_hier("caves")
    md0 = hw.macro_density("uniform", 0, 0, 0, {"solidity": 0.4})
    r1 = hw.generate_chunk(fine_ts, mts, 0, 0, 0, 12345, macro_density=md0)
    r2 = hw.generate_chunk(fine_ts, mts, 0, 0, 0, 12345, macro_density=md0)
    det_ok = (r1.ok and r2.ok
              and np.array_equal(r1.fine_tiles, r2.fine_tiles)
              and np.array_equal(r1.macro_tiles, r2.macro_tiles)
              and np.array_equal(r1.voxels, r2.voxels)
              and r1.tolerance == r2.tolerance
              and r1.attempts == r2.attempts)
    check("generate_chunk deterministic (fresh worlds)", det_ok,
          f"tol={r1.tolerance} attempts={r1.attempts}")

    # -- 7. 2x2x2 chunk regions for caves and grove --------------------------
    regions = {
        "caves": [(-1, 0, 0), (0, 0, 0), (-1, 1, 0), (0, 1, 0),
                  (-1, 0, 1), (0, 0, 1), (-1, 1, 1), (0, 1, 1)],
        "grove": [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
                  (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)],
    }
    for preset, coords in regions.items():
        t0 = time.perf_counter()
        fts, mts = hw.learn_for_preset(preset)
        fw: dict = {}
        mw: dict = {}
        results, vol, origin = hw.generate_region(
            fts, mts, coords, 7, field="uniform",
            field_args={"solidity": 0.4}, max_attempts=4,
            fine_world=fw, macro_world=mw, return_volume=True)
        dt = time.perf_counter() - t0
        print(f"  [{preset}] 8 chunks in {dt:.2f}s, "
              f"fine_tiles={fts.n}, macro_tiles={mts.n}", flush=True)

        fine_bad = sum(len(rf.check_chunk(fts, r.fine_tiles))
                       for r in results.values())
        macro_bad = sum(len(hw.check_macro_chunk(mts, r.macro_tiles))
                        for r in results.values())
        check(f"{preset}: fine/macro adjacency inside chunks",
              fine_bad == 0 and macro_bad == 0,
              f"fine_bad={fine_bad} macro_bad={macro_bad}")

        allowed = hw.fine_compatible_macro_mask(fts, mts)
        allowed_ok = (allowed != 0 and all(
            ((allowed >> int(t)) & 1)
            for r in results.values() for t in r.macro_tiles))
        check(f"{preset}: macro tiles restricted to fine-compatible mask",
              allowed_ok, f"allowed={allowed.bit_count()}/{mts.n}")

        voxel_ok = True
        palette = set(fts.palette)
        for c, r in results.items():
            v = r.voxels
            if v.shape != (16, 16, 16) or v.dtype != np.uint8:
                voxel_ok = False
            if not set(np.unique(v)).issubset(palette):
                voxel_ok = False
            if not np.array_equal(v, hw.fine_tiles_to_voxels(fts, r.fine_tiles)):
                voxel_ok = False
            if r.fine_tiles.shape != (512,) or r.macro_tiles.shape != (64,):
                voxel_ok = False
            if not r.ok:
                voxel_ok = False
        check(f"{preset}: voxel shape/material sanity", voxel_ok)

        # Morton-keyed world storage: chunk range containment and counts
        world_ok = True
        all_fine_keys = set()
        all_macro_keys = set()
        for c in coords:
            fent = hw.chunk_entries(fw, *c)
            ment = hw.chunk_entries(mw, *c)
            if len(fent) != 512 or len(ment) != 64:
                world_ok = False
            if set(fent) != set(hw.fine_chunk_keys(*c)):
                world_ok = False
            if set(ment) != set(hw.macro_chunk_keys(*c)):
                world_ok = False
            all_fine_keys.update(fent)
            all_macro_keys.update(ment)
            for dom in fent.values():
                dom = int(dom)
                if dom <= 0 or (dom & (dom - 1)) or dom.bit_length() > fts.n:
                    world_ok = False
            for dom in ment.values():
                dom = int(dom)
                if dom <= 0 or (dom & (dom - 1)) or dom.bit_length() > mts.n:
                    world_ok = False
            if not hw.chunks_in_fine_world(fw) >= set(coords):
                world_ok = False
        if len(fw) != len(all_fine_keys) or len(mw) != len(all_macro_keys):
            world_ok = False
        if len(fw) != 8 * 512 or len(mw) != 8 * 64:
            world_ok = False
        # all stored keys belong to one of the requested chunk ranges
        for k in fw:
            if not any(hw.in_chunk_range(k, *c) for c in coords):
                world_ok = False
        for k in mw:
            if not any(hw.in_chunk_range(k, *c) for c in coords):
                world_ok = False
        check(f"{preset}: Morton world keys/domains stored per chunk range",
              world_ok,
              f"fine_keys={len(fw)} macro_keys={len(mw)}")

        # stitched volume placement
        stitch_ok = (vol.shape == (32, 32, 32))
        lo = [min(c[i] for c in coords) for i in range(3)]
        if origin != tuple(v * 16 for v in lo):
            stitch_ok = False
        for c, r in results.items():
            off = [(c[i] - lo[i]) * 16 for i in range(3)]
            if not np.array_equal(
                    vol[off[0]:off[0] + 16, off[1]:off[1] + 16,
                        off[2]:off[2] + 16], r.voxels):
                stitch_ok = False
        check(f"{preset}: stitched region volume", stitch_ok)

        sr = hw.seam_report(fts, mts, results)
        fine_seam_total = sum(v["fine"] for axes in sr.values()
                              for v in axes.values())
        macro_seam_total = sum(v["macro"] for axes in sr.values()
                               for v in axes.values())
        seam_entries = sum(len(axes) for axes in sr.values())
        check(f"{preset}: seam report structure",
              seam_entries == 12 and fine_seam_total >= 0
              and macro_seam_total >= 0,
              f"fine_bits={fine_seam_total} macro_bits={macro_seam_total}")

        vw = hw.validate_world(fts, mts, fw, mw)
        check(f"{preset}: validate_world counts",
              vw["fine_cells"] == 4096 and vw["macro_cells"] == 512,
              f"fine_viol={vw['fine_violations']} "
              f"macro_viol={vw['macro_violations']}")

    total = time.perf_counter() - t_start
    print(f"\n{'PASS' if fails == 0 else 'FAIL'}: {fails} failed check(s), "
          f"{total:.2f}s total", flush=True)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
