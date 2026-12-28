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
    CSG_PRESETS, PRUNED_PRESETS, LayeredWorld, S_BASE, S_TOP, S_CARVE,
    S_DETAIL, S_FINAL, reference_reachable, reference_reachable_chunk,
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

# First sky macro-cell start (world y) for the upward-infinite floating
# structures; caverns intentionally has no upward sky layer.
SKY_STARTS = {"garden": 48, "spires": 80, "crystals": 64}
SKY_CELL = 48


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


def find_deep_cavern_pair(k, ts, seed):
    """Find a deep (y <= -49) cavern chunk pair with carved tunnel contacts."""
    for cy in (-4, -6, -10):
        pairs = (
            ((0, cy, 0), (1, cy, 0)),
            ((0, cy, 0), (0, cy, 1)),
            ((1, cy, 1), (2, cy, 1)),
            ((1, cy, 0), (1, cy, 1)),
        )
        for a, b in pairs:
            lw = gen_primitives(k, ts, seed, "caverns", [a, b])
            va = lw.layer_voxels(S_CARVE, a).copy()
            vb = lw.layer_voxels(S_CARVE, b).copy()
            fa, fb, axis = face_arrays(a, b, va, vb)
            contacts = face_contacts(a, axis, fa, fb)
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
        lw = LayeredWorld(k, ts, seed=seed, field="plateaus",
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

        # 8. Pruned mode: its own seeded candidate-scaffold presets are
        #    carved/eroded and then LNH BFS pruning deletes severed islands.
        #    Cover determinism, seed variation, order/chunk independence,
        #    streaming, cross-face seams, reference match, a meaningful pruned
        #    fraction, distinct shapes, vertical coverage and the empty-DETAIL
        #    CSG quirk chunk.
        mode_val_ok = True
        try:
            LayeredWorld(k, ts, mode="pruned", csg_preset="garden")
            mode_val_ok = False
        except ValueError:
            pass
        try:
            LayeredWorld(k, ts, mode="primitives", csg_preset="lattice")
            mode_val_ok = False
        except ValueError:
            pass
        if LayeredWorld(k, ts, mode="pruned").csg_preset != PRUNED_PRESETS[0]:
            mode_val_ok = False
        if LayeredWorld(k, ts, mode="primitives").csg_preset != CSG_PRESETS[0]:
            mode_val_ok = False
        print(f"mode-dependent csg_preset validation: ok={mode_val_ok}",
              flush=True)
        if not mode_val_ok:
            fails += 1

        pruned_region = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 2, 0)]
        pruned_shapes = {}
        pruned_ok = True
        for name in PRUNED_PRESETS:
            raw_p = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                 csg_preset=name, prune=False)
            raw_p.generate_region(pruned_region)
            raw_chunks = {x: raw_p.voxels(x).copy() for x in pruned_region}

            # CSG quirk chunk: high chunk with no ground and empty DETAIL.
            qc = (0, 2, 0)
            base_q = raw_p.layer_voxels(S_BASE, qc).copy()
            top_q = raw_p.layer_voxels(S_TOP, qc).copy()
            carve_q = raw_p.layer_voxels(S_CARVE, qc).copy()
            detail_q = raw_p.layer_voxels(S_DETAIL, qc).copy()
            exp_q = np.where(top_q != 0, top_q, base_q)
            exp_q = np.where(carve_q != 0, 0, exp_q)
            exp_q = np.where(exp_q != 0, exp_q, detail_q)
            quirk_ok = (np.array_equal(raw_chunks[qc], exp_q)
                        and not detail_q.any()
                        and bool(raw_chunks[qc].any()))

            pr_p = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                csg_preset=name)
            pr_p.generate_region(pruned_region)
            pr_chunks = {x: pr_p.voxels(x).copy() for x in pruned_region}
            ref_pr = reference_reachable(raw_chunks, seed_y=2, boundary=True)
            match = all(
                np.array_equal(pr_chunks[x],
                               np.where(ref_pr[x], raw_chunks[x], 0))
                for x in pruned_region)
            raw_total = sum(int((v != 0).sum()) for v in raw_chunks.values())
            kept_total = sum(int((v != 0).sum()) for v in pr_chunks.values())
            pruned_total = raw_total - kept_total
            frac = pruned_total / max(raw_total, 1)

            # Determinism / order independence / chunk independence / streaming.
            raw_rev = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                   csg_preset=name, prune=False)
            raw_rev.generate_region(list(reversed(pruned_region)))
            order_ok = all(
                np.array_equal(raw_chunks[x], raw_rev.voxels(x))
                for x in pruned_region)
            repro_ok = np.array_equal(raw_chunks[(0, 0, 0)],
                                      raw_rev.voxels((0, 0, 0)))
            raw_single = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                      csg_preset=name, prune=False)
            raw_single.generate_chunk(qc)
            chunk_indep = np.array_equal(raw_chunks[qc],
                                         raw_single.voxels(qc))
            pr_single = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                     csg_preset=name)
            pr_single.generate_chunk(qc)
            stream_ok = np.array_equal(pr_chunks[qc], pr_single.voxels(qc))
            diff_p = LayeredWorld(k, ts, seed=(seed + 1) & 0xFFFFFFFFFFFFFFFF,
                                  mode="pruned", csg_preset=name, prune=False)
            diff_p.generate_region([(0, 0, 0)])
            diff_ok = not np.array_equal(raw_chunks[(0, 0, 0)],
                                         diff_p.voxels((0, 0, 0)))

            # Cross-face seam pair with actual contacts; solo chunks must match
            # the pair-generated chunks (pure function of world coords).
            seam_pair = None
            contacts = 0
            for a, b in (((0, 0, 0), (1, 0, 0)),
                         ((0, 0, 0), (0, 1, 0)),
                         ((0, 1, 0), (0, 2, 0))):
                va = raw_chunks[a]
                vb = raw_chunks[b]
                if a[0] + 1 == b[0]:
                    c = int(((va[15] != 0) & (vb[0] != 0)).sum())
                elif a[1] + 1 == b[1]:
                    c = int(((va[:, 15, :] != 0) & (vb[:, 0, :] != 0)).sum())
                else:
                    c = int(((va[:, :, 15] != 0) & (vb[:, :, 0] != 0)).sum())
                if c > 0:
                    seam_pair, contacts = (a, b), c
                    break
            seam_indep = False
            if seam_pair is not None:
                a, b = seam_pair
                sa = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                  csg_preset=name, prune=False)
                sa.generate_chunk(a)
                solo_a = sa.voxels(a).copy()
                sb = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                  csg_preset=name, prune=False)
                sb.generate_chunk(b)
                solo_b = sb.voxels(b).copy()
                seam_indep = (np.array_equal(raw_chunks[a], solo_a)
                              and np.array_equal(raw_chunks[b], solo_b))

            pruned_shapes[name] = pr_chunks[(0, 0, 0)].tobytes()
            vertical_ok = bool(raw_chunks[(0, 2, 0)].any())
            ok = (match and quirk_ok and order_ok and repro_ok
                  and chunk_indep and stream_ok and diff_ok and seam_indep
                  and vertical_ok and contacts > 0 and kept_total > 0
                  and pruned_total > 0 and frac >= 0.12)
            if not ok:
                pruned_ok = False
            print(f"pruned {name}: ok={ok} match={match} quirk={quirk_ok} "
                  f"raw={raw_total} kept={kept_total} pruned={pruned_total} "
                  f"frac={frac:.3f} seam={seam_pair}:{contacts} "
                  f"indep={seam_indep} order={order_ok} chunk={chunk_indep} "
                  f"stream={stream_ok} repro={repro_ok} seed={diff_ok} "
                  f"vertical={vertical_ok}", flush=True)
        pruned_distinct = len(set(pruned_shapes.values())) == len(PRUNED_PRESETS)
        print(f"pruned presets {PRUNED_PRESETS}: distinct={pruned_distinct}",
              flush=True)
        if not (pruned_ok and pruned_distinct):
            fails += 1

        # 7c. Infinite upward pruned scaffolds: vertical spines have no
        #     ceiling, high branches are ground-connected, and BFS still
        #     removes cut interior islands at arbitrary altitude.
        pruned_sky_ok = True
        for name in PRUNED_PRESETS:
            far_c = (1, 79, 1)
            far_up = (1, 80, 1)
            higher_c = (1, 124, 1)
            raw_far_lw = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                      csg_preset=name, prune=False)
            raw_far_lw.generate_chunk(far_c)
            raw_far = raw_far_lw.voxels(far_c).copy()
            base_f = raw_far_lw.layer_voxels(S_BASE, far_c).copy()
            top_f = raw_far_lw.layer_voxels(S_TOP, far_c).copy()
            carve_f = raw_far_lw.layer_voxels(S_CARVE, far_c).copy()
            detail_f = raw_far_lw.layer_voxels(S_DETAIL, far_c).copy()
            exp_f = np.where(top_f != 0, top_f, base_f)
            exp_f = np.where(carve_f != 0, 0, exp_f)
            exp_f = np.where(exp_f != 0, exp_f, detail_f)
            csg_far = np.array_equal(raw_far, exp_f)
            ref_far = reference_reachable_chunk(raw_far, far_c, seed_y=2,
                                                boundary=True)
            pr_far_lw = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                     csg_preset=name)
            pr_far_lw.generate_chunk(far_c)
            pr_far = pr_far_lw.voxels(far_c).copy()
            match_far = np.array_equal(pr_far,
                                       np.where(ref_far, raw_far, 0))
            raw_n = int((raw_far != 0).sum())
            kept_n = int((pr_far != 0).sum())
            pruned_n = raw_n - kept_n

            raw_hi_lw = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                     csg_preset=name, prune=False)
            raw_hi_lw.generate_chunk(higher_c)
            hi_any = bool(raw_hi_lw.voxels(higher_c).any())

            pair_lw = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                   csg_preset=name, prune=False)
            pair_lw.generate_region([far_c, far_up])
            pair_far = pair_lw.voxels(far_c).copy()
            pair_up = pair_lw.voxels(far_up).copy()
            solo_up_lw = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                      csg_preset=name, prune=False)
            solo_up_lw.generate_chunk(far_up)
            solo_up = solo_up_lw.voxels(far_up).copy()
            seam_ok = (np.array_equal(pair_far, raw_far)
                       and np.array_equal(pair_up, solo_up))
            contacts = int(((raw_far[:, 15, :] != 0) &
                            (pair_up[:, 0, :] != 0)).sum())

            # Ground-only whole-region BFS: the high chunk must stay connected
            # to the surface through its spine, while detached islands prune.
            region = [(1, cy, 1) for cy in range(0, 5)]
            raw_g_lw = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                    csg_preset=name, prune=False)
            raw_g_lw.generate_region(region)
            raw_g = {c: raw_g_lw.voxels(c).copy() for c in region}
            ref_g = reference_reachable(raw_g, seed_y=2)
            pr_g_lw = LayeredWorld(k, ts, seed=seed, mode="pruned",
                                   csg_preset=name, prune_boundary=False)
            pr_g_lw.generate_region(region)
            ground_match = all(
                np.array_equal(pr_g_lw.voxels(c),
                               np.where(ref_g[c], raw_g[c], 0))
                for c in region)
            high_c = (1, 4, 1)
            high_kept = bool(pr_g_lw.voxels(high_c).any())

            ok = (match_far and csg_far and raw_n > 0 and kept_n > 0
                  and pruned_n > 0 and bool(carve_f.any()) and hi_any
                  and seam_ok and contacts > 0 and ground_match
                  and high_kept)
            if not ok:
                pruned_sky_ok = False
            print(f"infinite pruned {name}: ok={ok} raw={raw_n} "
                  f"kept={kept_n} pruned={pruned_n} match={match_far} "
                  f"csg={csg_far} carve={bool(carve_f.any())} "
                  f"far={bool(raw_n)} higher={hi_any} seam={seam_ok}:"
                  f"{contacts} ground_match={ground_match} "
                  f"ground_kept={high_kept}", flush=True)
        if not pruned_sky_ok:
            fails += 1

        # 8b. Seeded primitive CSG presets: same seed reproduces
        #     bit-identically, a different seed changes the chunk, adjacent
        #     chunks seam together, and chunks are region/order independent.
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

            def gen(coords, s=seed, n=name):
                lw = gen_primitives(k, ts, s, n, coords)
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

        # 9. Primitive CSG geometry presets: distinct shapes, non-empty chunks,
        #    CSG reference match, and tall/deep presets populate chunks far
        #    from y=0 (not just a single slab height).
        shapes = {}
        presets_ok = True
        for name in CSG_PRESETS:
            lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                              csg_preset=name)
            lw.generate_region([(0, 0, 0), (0, 1, 0)])
            v0 = lw.voxels((0, 0, 0)).copy()
            shapes[name] = v0.tobytes()
            qc = (0, 1, 0)
            base_q = lw.layer_voxels(S_BASE, qc).copy()
            top_q = lw.layer_voxels(S_TOP, qc).copy()
            carve_q = lw.layer_voxels(S_CARVE, qc).copy()
            detail_q = lw.layer_voxels(S_DETAIL, qc).copy()
            exp_q = np.where(top_q != 0, top_q, base_q)
            exp_q = np.where(carve_q != 0, 0, exp_q)
            exp_q = np.where(exp_q != 0, exp_q, detail_q)
            if not (np.array_equal(lw.voxels(qc), exp_q) and bool(v0.any())):
                presets_ok = False
        distinct_ok = len(set(shapes.values())) == len(CSG_PRESETS)
        cross_distinct = not (set(pruned_shapes.values()) & set(shapes.values()))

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
        presets_all_ok = (presets_ok and distinct_ok and vertical_ok
                          and cross_distinct)
        print(f"CSG presets {CSG_PRESETS}: distinct={distinct_ok} "
              f"csg_reference={presets_ok} vertical={vertical_ok} "
              f"pruned_distinct_from_primitives={cross_distinct} "
              f"vertical_chunks={vertical_hits}", flush=True)
        if not presets_all_ok:
            fails += 1

        # 9b. Infinite vertical primitives: caverns has a floorless 3D tunnel/
        #     chamber lattice downward; garden/spires/crystals have elaborate
        #     floating sky structures upward in all four LNH layers.  Check far
        #     vertical chunks, layer coverage, CSG reference match and deep
        #     cross-face seams.
        vertical_inf_ok = True
        deep_pair, deep_lw, deep_contacts = find_deep_cavern_pair(
            k, ts, seed)
        deep_ok = deep_pair is not None and deep_contacts > 0
        if deep_pair is not None:
            da, db = deep_pair
            solo = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                csg_preset="caverns")
            solo.generate_chunk(da)
            solo_b = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                  csg_preset="caverns")
            solo_b.generate_chunk(db)
            deep_ok = deep_ok and (
                np.array_equal(solo.voxels(da), deep_lw.voxels(da))
                and np.array_equal(solo_b.voxels(db), deep_lw.voxels(db)))
        # Far below the old -24 floor: strata exists, and at least one of a
        # few chunks has carved tunnels/chambers there too.
        far_deep = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                csg_preset="caverns")
        far_deep.generate_chunk((0, -20, 0))
        far_base = bool(far_deep.layer_voxels(S_BASE, (0, -20, 0)).any())
        far_carve = False
        for c in ((0, -20, 0), (1, -20, 0), (0, -20, 1), (1, -20, 1)):
            lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                              csg_preset="caverns")
            lw.generate_chunk(c)
            if lw.layer_voxels(S_CARVE, c).any():
                far_carve = True
                break
        deep_ok = deep_ok and far_base and far_carve
        if not deep_ok:
            vertical_inf_ok = False
        print(f"infinite caverns: ok={deep_ok} deep_pair={deep_pair} "
              f"contacts={deep_contacts} far_base={far_base} "
              f"far_carve={far_carve}", flush=True)

        sky_ok = True
        for name in ("garden", "spires", "crystals"):
            start_cy = SKY_STARTS[name] // 16
            layer_seen = {S_BASE: False, S_TOP: False, S_CARVE: False,
                          S_DETAIL: False}
            csg_ok = True
            sky_final_any = False

            def check_sky_chunk(c):
                nonlocal csg_ok, sky_final_any
                lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                  csg_preset=name)
                lw.generate_chunk(c)
                base = lw.layer_voxels(S_BASE, c)
                top = lw.layer_voxels(S_TOP, c)
                carve = lw.layer_voxels(S_CARVE, c)
                detail = lw.layer_voxels(S_DETAIL, c)
                final = lw.voxels(c)
                exp = np.where(top != 0, top, base)
                exp = np.where(carve != 0, 0, exp)
                exp = np.where(exp != 0, exp, detail)
                if not np.array_equal(final, exp):
                    csg_ok = False
                for s_id, arr in ((S_BASE, base), (S_TOP, top),
                                  (S_CARVE, carve), (S_DETAIL, detail)):
                    if arr.any():
                        layer_seen[s_id] = True
                if final.any():
                    sky_final_any = True

            # Center x/z column of the first sky macro-cell: 3 vertical chunks.
            cy0 = start_cy + 1
            checked = set()
            for cy in (cy0 - 1, cy0, cy0 + 1):
                c = (1, cy, 1)
                checked.add(c)
                check_sky_chunk(c)
            # Detail features can sit outside the center x/z column for some
            # seeds; scan the rest of the 48^3 cell only if a layer is missing.
            if not (all(layer_seen.values()) and sky_final_any):
                for cx in (0, 1, 2):
                    for cz in (0, 1, 2):
                        for cy in (cy0 - 1, cy0, cy0 + 1):
                            c = (cx, cy, cz)
                            if c not in checked:
                                check_sky_chunk(c)
            # Far upward: same cell-relative center x/z column at iy=25; the
            # object body is always in one of the cell's three vertical chunks.
            far_cy = start_cy + 3 * 25
            far_any = False
            for cy in (far_cy, far_cy + 1, far_cy + 2):
                far_c = (1, cy, 1)
                lw_far = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                      csg_preset=name)
                lw_far.generate_chunk(far_c)
                if lw_far.voxels(far_c).any():
                    far_any = True
                    break
            layers_ok = all(layer_seen.values())
            ok = csg_ok and sky_final_any and far_any and layers_ok
            if not ok:
                sky_ok = False
            print(f"infinite sky {name}: ok={ok} first_chunks_nonempty="
                  f"{sky_final_any} far_chunk={far_cy}..{far_cy + 2}:{far_any} "
                  f"layers={ {int(s): bool(v) for s, v in layer_seen.items()} } "
                  f"csg={csg_ok}", flush=True)
        if not (vertical_inf_ok and sky_ok):
            fails += 1

        # 10. Regression for set-operation quirks: debris chunks with an empty
        #     DETAIL layer used to lose most records on real hardware (self-AND
        #     copy into a lower structure index).  CSG output must match the
        #     set algebra over the raw layers on these chunks too.
        debris_chunks = {name: find_debris_chunk(k, ts, seed, name)
                         for name in SEEDED_PRESETS}
        print(f"debris chunks: {debris_chunks}", flush=True)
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
