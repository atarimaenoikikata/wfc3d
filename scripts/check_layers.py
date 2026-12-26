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


def find_garden_debris_chunk(k, ts, seed):
    """Find a seeded garden chunk with interior floating debris and no DETAIL.

    Garden debris is hash-placed per 48x48 macro-cell (3x3 chunks) above the
    blobs/caps, so scan a few macro-cells' y=2 chunks for one that has a
    detached piece removed by boundary-seeded BFS pruning and an empty DETAIL
    layer (the hardware CSG quirk case).
    """
    for cell_x in range(4):
        for cell_z in range(4):
            for lx in range(3):
                for lz in range(3):
                    c = (cell_x * 3 + lx, 2, cell_z * 3 + lz)
                    lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                                      csg_preset="garden")
                    lw.generate_region([c])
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
    raise RuntimeError("no seeded garden debris chunk found")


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

        # 8. Primitives + LNH BFS mode: seeded garden floating debris is removed
        #    while the grounded blobs/roots/moss survive (matches the NumPy
        #    reference).  Debris is hash-placed per 48x48 macro-cell, so find a
        #    chunk that actually contains detached interior debris.
        garden_debris_chunk = find_garden_debris_chunk(k, ts, seed)
        region = [(0, 0, 0), (0, 1, 0), garden_debris_chunk]
        raw_p = LayeredWorld(k, ts, seed=seed, mode="primitives",
                             csg_preset="garden")
        raw_p.generate_region(region)
        raw_chunks = {c: raw_p.voxels(c).copy() for c in region}
        pr_p = LayeredWorld(k, ts, seed=seed, mode="pruned",
                            csg_preset="garden")
        pr_p.generate_region(region)
        pr_chunks = {c: pr_p.voxels(c).copy() for c in region}
        ref_pr = reference_reachable(raw_chunks, seed_y=2, boundary=True)
        pr_ok = all(
            np.array_equal(pr_chunks[c], np.where(ref_pr[c], raw_chunks[c], 0))
            for c in region)
        raw_total = sum(int((v != 0).sum()) for v in raw_chunks.values())
        kept_total = sum(int((v != 0).sum()) for v in pr_chunks.values())
        pruned_total = raw_total - kept_total
        pr_ok = (pr_ok and pruned_total > 0 and kept_total > 0
                 and int((pr_chunks[garden_debris_chunk] != 0).sum())
                 < int((raw_chunks[garden_debris_chunk] != 0).sum()))
        print(f"primitives + LNH BFS pruning: match={pr_ok} "
              f"raw={raw_total} kept={kept_total} pruned={pruned_total} "
              f"debris_chunk={garden_debris_chunk}", flush=True)
        if not pr_ok:
            fails += 1

        # 8b. Seeded garden CSG preset: same seed reproduces bit-identically,
        #     a different seed changes the chunk, and independently generated
        #     adjacent chunks seam together (a blob/feature crosses the face).
        def gen_garden(coords, s):
            lw = LayeredWorld(k, ts, seed=s, mode="primitives",
                              csg_preset="garden")
            lw.generate_region(list(coords))
            return {c: lw.voxels(c).copy() for c in coords}

        seam_pair = None
        seam_reg = None
        seam_contacts = 0
        for a, b in (((0, 0, 0), (1, 0, 0)),
                     ((0, 0, 0), (0, 0, 1)),
                     ((1, 0, 0), (2, 0, 0)),
                     ((0, 1, 0), (1, 1, 0))):
            reg_ab = gen_garden([a, b], seed)
            if a[0] + 1 == b[0]:
                fa, fb, yaxis = reg_ab[a][15], reg_ab[b][0], 0
            elif a[2] + 1 == b[2]:
                fa, fb, yaxis = (reg_ab[a][:, :, 15], reg_ab[b][:, :, 0], 1)
            else:
                fa, fb, yaxis = (reg_ab[a][:, 15, :], reg_ab[b][:, 0, :], 0)
            ythr = max(0, 5 - a[1] * 16)  # world y > 4 is above the ground
            both = (fa != 0) & (fb != 0)
            if yaxis == 0:
                contacts = (int(both[ythr:].sum())
                            if both.shape[0] > ythr else 0)
            else:
                contacts = (int(both[:, ythr:].sum())
                            if both.shape[1] > ythr else 0)
            if contacts > 0:
                seam_pair, seam_reg, seam_contacts = (a, b), reg_ab, contacts
                break
        if seam_pair is None:
            seam_ok = False
        else:
            a, b = seam_pair
            rev_ab = gen_garden([b, a], seed)
            again_ab = gen_garden([a, b], seed)
            alone_a = gen_garden([a], seed)[a]
            alone_b = gen_garden([b], seed)[b]
            reproducible = all(
                np.array_equal(seam_reg[c], again_ab[c]) for c in (a, b))
            order_indep = all(
                np.array_equal(seam_reg[c], rev_ab[c]) for c in (a, b))
            chunk_indep = (np.array_equal(seam_reg[a], alone_a)
                           and np.array_equal(seam_reg[b], alone_b))
            diff_chunk = gen_garden(
                [a], (seed + 1) & 0xFFFFFFFFFFFFFFFF)[a]
            diff_ok = not np.array_equal(seam_reg[a], diff_chunk)
            seam_ok = (reproducible and order_indep and chunk_indep
                       and diff_ok and seam_contacts > 0)
        print(f"seeded garden checks: seam={seam_ok} "
              f"pair={seam_pair} cross_face_contacts={seam_contacts}", flush=True)
        if not seam_ok:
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
        high_checks = (("spires", (0, 3, 1)),
                       ("caverns", (0, -2, 0)),
                       ("crystals", (1, 1, 1)))
        vertical_ok = True
        for name, c in high_checks:
            lw = LayeredWorld(k, ts, seed=seed, mode="primitives",
                              csg_preset=name)
            lw.generate_region([c])
            if int((lw.voxels(c) != 0).sum()) == 0:
                vertical_ok = False
        presets_all_ok = presets_ok and distinct_ok and vertical_ok
        print(f"CSG presets {CSG_PRESETS}: distinct={distinct_ok} "
              f"reference_pruning={presets_ok} vertical={vertical_ok}",
              flush=True)
        if not presets_all_ok:
            fails += 1

        # 10. Regression for set-operation quirks: debris chunks with an empty
        #     DETAIL layer used to lose most records on real hardware (self-AND
        #     copy into a lower structure index).  CSG output must match the
        #     set algebra over the raw layers on these chunks too.
        quirk_chunks = (("garden", garden_debris_chunk),
                        ("spires", (-2, 2, -2)),
                        ("crystals", (-2, 2, -2)))
        quirk_ok = True
        for name, c in quirk_chunks:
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
            if name == "garden" and (detail != 0).any():
                quirk_ok = False
                print(f"  garden quirk chunk has DETAIL: {c}", flush=True)
        print(f"CSG quirk chunks (empty DETAIL): match={quirk_ok}", flush=True)
        if not quirk_ok:
            fails += 1

        print("OK" if fails == 0 else f"{fails} failure(s)", flush=True)
        return 1 if fails else 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
