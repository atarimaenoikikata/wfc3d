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
    CSG_PRESETS, LayeredWorld, S_BASE, S_TOP, S_CARVE, S_DETAIL, S_FINAL,
    reference_reachable, reference_reachable_chunk,
)
from wfc3d.world import chunks_around


SEEDED_PRESETS = ("garden", "spires", "caverns", "crystals")

# Debris bands sit in the interior of these chunk y-bands so boundary-seeded
# BFS pruning removes detached pieces without boundary seeds rescuing them.
DEBRIS_BAND_CY = {"garden": 2, "spires": 4, "caverns": 3, "crystals": 3}

# Adjacent chunk pairs likely to have a non-ground feature crossing the shared
# face for each preset.  The tests scan these until one has cross-face contacts.
SEAM_CANDIDATES = {
    "garden": [
        ((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (2, 0, 0)), ((0, 1, 0), (1, 1, 0)),
        ((0, 0, 1), (1, 0, 1)), ((1, 1, 1), (2, 1, 1)),
    ],
    "spires": [
        ((0, 0, 1), (1, 0, 1)), ((1, 0, 1), (2, 0, 1)),
        ((0, 1, 1), (1, 1, 1)), ((1, 1, 1), (2, 1, 1)),
        ((1, 0, 0), (1, 0, 1)), ((1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 0)),
    ],
    "caverns": [
        ((0, -1, 0), (0, -1, 1)), ((0, -1, 0), (1, -1, 0)),
        ((1, -1, 1), (2, -1, 1)), ((0, -1, 1), (1, -1, 1)),
        ((0, -1, 0), (0, -1, -1)), ((1, -1, 0), (1, -1, 1)),
        ((0, 0, 0), (0, 0, 1)), ((0, 0, 0), (1, 0, 0)),
    ],
    "crystals": [
        ((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (2, 0, 0)),
        ((1, 1, 1), (2, 1, 1)), ((0, 1, 1), (1, 1, 1)),
        ((1, 0, 1), (1, 0, 2)), ((0, 0, 1), (0, 0, 2)),
        ((0, 1, 0), (1, 1, 0)),
    ],
}
# Above-ground threshold for non-ground feature contacts (ground max y).
SEAM_Y_THRESHOLD = {"garden": 4, "spires": 10, "crystals": 10}


def find_debris_chunk(k, ts, seed, preset):
    """Find a seeded chunk with interior floating debris and no DETAIL.

    Debris is hash-placed per 48x48 macro-cell above every preset's caps, so
    scan a few macro-cells' debris-band chunks for one that has a detached
    piece removed by boundary-seeded BFS pruning and an empty DETAIL layer
    (the hardware CSG quirk case).
    """
    cy = DEBRIS_BAND_CY[preset]
    for cell_x in range(4):
        for cell_z in range(4):
            for lx in range(3):
                for lz in range(3):
                    c = (cell_x * 3 + lx, cy, cell_z * 3 + lz)
                    lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                      csg_preset=preset)
                    lw.generate_chunk(c)
                    v = lw.voxels(c).copy()
                    if not v.any():
                        continue
                    detail = lw.layer_voxels(S_DETAIL, c)
                    if detail.any():
                        continue
                    ref = reference_reachable_chunk(v, c, seed_y=2,
                                                    boundary=True)
                    if int(((v != 0) & ~ref).sum()) > 0:
                        return c
    raise RuntimeError(f"no seeded {preset} debris chunk found")


def gen_primitives(k, ts, seed, preset, coords):
    lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                      csg_preset=preset)
    lw.generate_region(list(coords))
    return lw


def face_arrays(a, b, va, vb):
    if a[0] + 1 == b[0] and a[1] == b[1] and a[2] == b[2]:
        return va[15], vb[0], "x"
    if a[2] + 1 == b[2] and a[0] == b[0] and a[1] == b[1]:
        return va[:, :, 15], vb[:, :, 0], "z"
    if a[1] + 1 == b[1] and a[0] == b[0] and a[2] == b[2]:
        return va[:, 15, :], vb[:, 0, :], "y"
    raise ValueError(f"chunks {a} and {b} are not face-adjacent")


def face_contacts(a, axis, fa, fb, threshold_y=None):
    both = (fa != 0) & (fb != 0)
    if threshold_y is not None and axis in ("x", "z"):
        ys = np.arange(16) + a[1] * 16
        if axis == "x":
            both = both[ys > threshold_y, :]
        else:
            both = both[:, ys > threshold_y]
    return int(both.sum())


def find_seam_pair(k, ts, seed, preset):
    """Return ((a, b), lw, contacts) for a pair with a feature crossing."""
    for a, b in SEAM_CANDIDATES[preset]:
        lw = gen_primitives(k, ts, seed, preset, [a, b])
        if preset == "caverns":
            va = lw.layer_voxels(S_CARVE, a).copy()
            vb = lw.layer_voxels(S_CARVE, b).copy()
            thr = None
        else:
            va = lw.voxels(a).copy()
            vb = lw.voxels(b).copy()
            thr = SEAM_Y_THRESHOLD[preset]
        fa, fb, axis = face_arrays(a, b, va, vb)
        contacts = face_contacts(a, axis, fa, fb, thr)
        if contacts > 0:
            return (a, b), lw, contacts
    return None, None, 0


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

        # 5. LNH BFS reachability: keep ground + connected pillar, prune a
        #    disconnected floating blob.  Compare with the NumPy reference.
        k.layer_clear(0)
        vox = np.zeros((16, 16, 16), np.uint8)
        vox[:, 0:2, :] = 1                  # ground slab y=0..1
        vox[4, 2:6, 4] = 2                  # pillar connected to ground
        vox[10:12, 8:10, 10:12] = 3         # floating debris
        st, loaded = k.layer_load(S_FINAL, 0, 0, 0, vox)
        ref_mask = reference_reachable_chunk(vox, (0, 0, 0), seed_y=1)
        ref_vox = np.where(ref_mask, vox, 0)
        p = k.layer_prune(S_FINAL, seed_y=1, coords=(0, 0, 0))
        _, found, got = k.layer_extract(S_FINAL, 0, 0, 0)
        bfs_ok = (st == 0 and np.array_equal(got, ref_vox)
                  and p["kept"] == int((ref_vox != 0).sum())
                  and p["pruned"] == int(((vox != 0) & ~ref_mask).sum())
                  and got[4, 5, 4] == 2 and got[10, 8, 10] == 0)
        print(f"LNH BFS single chunk: match={bfs_ok} kept={p['kept']} "
              f"pruned={p['pruned']} seeds={p['seeds']} "
              f"cycles={p['cycles']} searches={p['searches']} "
              f"inserts={p['inserts']}", flush=True)
        if not bfs_ok:
            fails += 1

        # 6. Cross-chunk reachability via chunk-boundary key arithmetic, and
        #    the boundary-seed option for streaming a single chunk.
        a = np.zeros((16, 16, 16), np.uint8)
        a[:, 0:2, :] = 1
        a[15, 1:3, 3] = 2                   # bridge leaves chunk 0 at x=15
        b = np.zeros((16, 16, 16), np.uint8)
        b[0, 2:9, 3] = 2                    # ... and enters chunk 1 at x=0
        b[8, 8, 8] = 3                      # floating debris in chunk 1
        chunks = {(0, 0, 0): a, (1, 0, 0): b}
        k.layer_clear(0)
        for c, v in chunks.items():
            k.layer_load(S_FINAL, *c, v)
        ref = reference_reachable(chunks, seed_y=1)
        p = k.layer_prune(S_FINAL, seed_y=1)
        _, _, ga = k.layer_extract(S_FINAL, 0, 0, 0)
        _, _, gb = k.layer_extract(S_FINAL, 1, 0, 0)
        cross_ok = (np.array_equal(ga, np.where(ref[(0, 0, 0)], a, 0))
                    and np.array_equal(gb, np.where(ref[(1, 0, 0)], b, 0))
                    and gb[0, 8, 3] == 2 and gb[8, 8, 8] == 0)
        print(f"LNH BFS cross-chunk: match={cross_ok} kept={p['kept']} "
              f"pruned={p['pruned']}", flush=True)
        if not cross_ok:
            fails += 1

        k.layer_clear(0)
        for c, v in chunks.items():
            k.layer_load(S_FINAL, *c, v)
        p = k.layer_prune(S_FINAL, seed_y=1, coords=(1, 0, 0), boundary=True)
        _, _, ga = k.layer_extract(S_FINAL, 0, 0, 0)
        _, _, gb = k.layer_extract(S_FINAL, 1, 0, 0)
        ref_b = reference_reachable(
            chunks, seed_y=1, boundary=True)[(1, 0, 0)]
        # Chunk 0 must stay untouched when pruning chunk 1 only.
        bound_ok = (np.array_equal(ga, a)
                    and np.array_equal(gb, np.where(ref_b, b, 0))
                    and gb[8, 8, 8] == 0 and gb[0, 8, 3] == 2)
        print(f"LNH BFS single-chunk boundary seeds: match={bound_ok} "
              f"kept={p['kept']} pruned={p['pruned']}", flush=True)
        if not bound_ok:
            fails += 1

        # 7. LayeredWorld external mode: upload FINAL and call prune_layer().
        k.layer_clear(0)
        lw_ext = LayeredWorld(k, ts, mode="external", prune_seed_y=1)
        lw_ext.load_layer(S_FINAL, (0, 0, 0), vox)
        pe = lw_ext.prune_layer()
        ext_ok = (np.array_equal(lw_ext.voxels((0, 0, 0)), ref_vox)
                  and lw_ext.layer_counts()["scratch"] == 0
                  and pe["kept"] == int((ref_vox != 0).sum())
                  and pe["pruned"] == int(((vox != 0) & ~ref_mask).sum()))
        print(f"LayeredWorld external prune: match={ext_ok} "
              f"kept={pe['kept']} pruned={pe['pruned']}", flush=True)
        if not ext_ok:
            fails += 1

        # 8. Primitives + LNH BFS mode: seeded floating debris is removed while
        #    grounded structures survive (matches the NumPy reference).  Debris
        #    is hash-placed per 48x48 macro-cell, so find a chunk per preset
        #    that actually contains detached interior debris.
        debris_chunks = {name: find_debris_chunk(k, ts, seed, name)
                         for name in SEEDED_PRESETS}
        print(f"debris chunks: {debris_chunks}", flush=True)
        pruning_ok = True
        for name in SEEDED_PRESETS:
            c = debris_chunks[name]
            region = [(0, 0, 0), c]
            raw_p = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                 csg_preset=name)
            raw_p.generate_region(region)
            raw_chunks = {x: raw_p.voxels(x).copy() for x in region}
            pr_p = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                csg_preset=name)
            pr_p.generate_region(region)
            pr_chunks = {x: pr_p.voxels(x).copy() for x in region}
            ref_pr = reference_reachable(raw_chunks, seed_y=2, boundary=True)
            match = all(
                np.array_equal(pr_chunks[x],
                               np.where(ref_pr[x], raw_chunks[x], 0))
                for x in region)
            raw_total = sum(int((v != 0).sum()) for v in raw_chunks.values())
            kept_total = sum(int((v != 0).sum()) for v in pr_chunks.values())
            pruned_total = raw_total - kept_total
            debris_raw = int((raw_chunks[c] != 0).sum())
            debris_kept = int((pr_chunks[c] != 0).sum())
            ok = (match and pruned_total > 0 and kept_total > 0
                  and debris_kept < debris_raw)
            if not ok:
                pruning_ok = False
            print(f"primitives + LNH BFS pruning {name}: match={ok} "
                  f"raw={raw_total} kept={kept_total} pruned={pruned_total} "
                  f"debris_chunk={c} debris={debris_raw}->{debris_kept}",
                  flush=True)
        if not pruning_ok:
            fails += 1

        # 8b. Seeded CSG presets: same seed reproduces bit-identically, a
        #     different seed changes the chunk, independently generated
        #     adjacent chunks seam together (a feature crosses the face), and
        #     chunks are independent of region/order/streaming.
        seeded_ok = True
        for name in SEEDED_PRESETS:
            pair, lw_ab, contacts = find_seam_pair(k, ts, seed, name)
            if pair is None:
                print(f"seeded {name} checks: no cross-face feature pair",
                      flush=True)
                seeded_ok = False
                continue
            a, b = pair
            seam_reg = {a: lw_ab.voxels(a).copy(),
                        b: lw_ab.voxels(b).copy()}

            def gen(coords, s=seed):
                lw = gen_primitives(k, ts, s, name, coords)
                return {c: lw.voxels(c).copy() for c in coords}

            rev_ab = gen([b, a])
            again_ab = gen([a, b])
            alone_a = gen([a])[a]
            alone_b = gen([b])[b]
            reproducible = all(
                np.array_equal(seam_reg[c], again_ab[c]) for c in (a, b))
            order_indep = all(
                np.array_equal(seam_reg[c], rev_ab[c]) for c in (a, b))
            chunk_indep = (np.array_equal(seam_reg[a], alone_a)
                           and np.array_equal(seam_reg[b], alone_b))
            diff_chunk = gen([a], (seed + 1) & 0xFFFFFFFFFFFFFFFF)[a]
            diff_ok = not np.array_equal(seam_reg[a], diff_chunk)
            ok = (reproducible and order_indep and chunk_indep
                  and diff_ok and contacts > 0)
            if not ok:
                seeded_ok = False
            print(f"seeded {name} checks: seam={ok} pair={pair} "
                  f"cross_face_contacts={contacts} repro={reproducible} "
                  f"order={order_indep} chunk={chunk_indep} "
                  f"diff_seed={diff_ok}", flush=True)
        if not seeded_ok:
            fails += 1

        # 9. CSG geometry presets: distinct shapes, non-empty chunks, pruning
        #    still matches the NumPy reference, and tall/deep presets populate
        #    chunks far from y=0 (not just a single slab height).
        shapes = {}
        presets_ok = True
        for name in CSG_PRESETS:
            lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                              csg_preset=name)
            lw.generate_region([(0, 0, 0)])
            v0 = lw.voxels((0, 0, 0)).copy()
            shapes[name] = v0.tobytes()

            raw_p = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                 csg_preset=name)
            raw_p.generate_region([(0, 1, 0)])
            rv = raw_p.voxels((0, 1, 0)).copy()
            pr_p = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                csg_preset=name)
            pr_p.generate_region([(0, 1, 0)])
            pv = pr_p.voxels((0, 1, 0)).copy()
            ref = reference_reachable({(0, 1, 0): rv}, seed_y=2,
                                      boundary=True)[(0, 1, 0)]
            if not (np.array_equal(pv, np.where(ref, rv, 0))
                    and int((v0 != 0).sum()) > 0):
                presets_ok = False
        distinct_ok = len(set(shapes.values())) == len(CSG_PRESETS)
        def cell_band_chunks(first, cy, cells=2):
            out = [first]
            for cell_x in range(cells):
                for cell_z in range(cells):
                    for lx in range(3):
                        for lz in range(3):
                            c = (cell_x * 3 + lx, cy, cell_z * 3 + lz)
                            if c not in out:
                                out.append(c)
            return out

        high_checks = (
            ("spires", cell_band_chunks((0, 3, 1), 3)),
            ("caverns", [(0, -2, 0)]),
            ("crystals", cell_band_chunks((1, 1, 1), 1)),
        )
        vertical_ok = True
        vertical_hits = {}
        for name, candidates in high_checks:
            hit = None
            for c in candidates:
                lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                  csg_preset=name)
                lw.generate_region([c])
                if int((lw.voxels(c) != 0).sum()) > 0:
                    hit = c
                    break
            vertical_hits[name] = hit
            if hit is None:
                vertical_ok = False
        presets_all_ok = presets_ok and distinct_ok and vertical_ok
        print(f"CSG presets {CSG_PRESETS}: distinct={distinct_ok} "
              f"reference_pruning={presets_ok} vertical={vertical_ok} "
              f"vertical_chunks={vertical_hits}", flush=True)
        if not presets_all_ok:
            fails += 1

        # 10. Regression for set-operation quirks: debris chunks with an empty
        #     DETAIL layer used to lose most records on real hardware (self-AND
        #     copy into a lower structure index).  CSG output must match the
        #     set algebra over the raw layers on these chunks too.
        quirk_ok = True
        for name in SEEDED_PRESETS:
            c = debris_chunks[name]
            lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                              csg_preset=name)
            lw.generate_region([c])
            base = lw.layer_voxels(S_BASE, c)
            top = lw.layer_voxels(S_TOP, c)
            carve = lw.layer_voxels(S_CARVE, c)
            detail = lw.layer_voxels(S_DETAIL, c)
            final = lw.voxels(c)
            exp = np.where(top != 0, top, base)
            exp = np.where(carve != 0, 0, exp)
            exp = np.where(exp != 0, exp, detail)
            if not np.array_equal(final, exp) or not (final != 0).any():
                quirk_ok = False
                print(f"  quirk chunk mismatch: {name} {c} "
                      f"final={int((final != 0).sum())} "
                      f"expected={int((exp != 0).sum())}", flush=True)
            if (detail != 0).any():
                quirk_ok = False
                print(f"  {name} quirk chunk has DETAIL: {c}", flush=True)
        print(f"CSG quirk chunks (empty DETAIL): match={quirk_ok} "
              f"chunks={debris_chunks}", flush=True)
        if not quirk_ok:
            fails += 1

        print("OK" if fails == 0 else f"{fails} failure(s)", flush=True)
        return 1 if fails else 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
