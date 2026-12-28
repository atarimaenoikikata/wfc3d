#!/usr/bin/env python3
"""Focused checks for the E region-graph Morton generator (profile ``regions``).

Run locally through gpc-emu, e.g.::

    LD_LIBRARY_PATH=$PWD/gpc-emu/target/release \
        python3 scripts/check_regions.py

Builds only the ``regions`` profile (pass ``--no-build`` to reuse an existing
image), then verifies profile bits, both presets on positive/negative chunks,
materials/determinism/payload, Morton extraction from structure 6, graph reset
via ``layer_clear(0)``, missing-module guards and adjacent-chunk seam stats.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Local emu development often keeps gpc64io next to the workspace root.
try:
    import gpc64io  # noqa: F401
except ModuleNotFoundError:
    for cand in (ROOT.parent, Path("/w/teracloud")):
        if (cand / "gpc64io" / "__init__.py").is_file():
            sys.path.append(str(cand))
            break

from wfc3d.gpc import Kernel, KernelError
from wfc3d.morton import (
    MAT_BARK, MAT_CHALK, MAT_GRASS, MAT_MOSS, MAT_STONE,
)
from wfc3d.profiles import MODULE_BITS, module_mask
from wfc3d.regions import DEFAULT_PRESET, MODE, PRESETS, World

ALLOWED_MATERIALS = {0, MAT_STONE, MAT_GRASS, MAT_CHALK, MAT_MOSS, MAT_BARK}
CHUNK_COORDS = [(-1, -2, 1), (1, -2, -1), (3, -1, 0)]
SEAM_PAIRS = [
    ((-1, -2, 1), (0, -2, 1)),   # +X, negative coords
    ((3, -1, 0), (4, -1, 0)),    # +X, crosses a 4-chunk region border
    ((1, -2, -1), (1, -2, 0)),   # +Z
]
SEAM_SEVERE_FRACTION = 0.5


def _faces(a, b, va, vb):
    (ax, ay, az), (bx, by, bz) = a, b
    if bx == ax + 1 and by == ay and bz == az:
        return va[15], vb[0]
    if bx == ax - 1 and by == ay and bz == az:
        return va[0], vb[15]
    if by == ay + 1 and bx == ax and bz == az:
        return va[:, 15, :], vb[:, 0, :]
    if by == ay - 1 and bx == ax and bz == az:
        return va[:, 0, :], vb[:, 15, :]
    if bz == az + 1 and bx == ax and by == ay:
        return va[:, :, 15], vb[:, :, 0]
    if bz == az - 1 and bx == ax and by == ay:
        return va[:, :, 0], vb[:, :, 15]
    raise ValueError(f"chunks {a} and {b} are not face-adjacent")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true",
                        help="do not rebuild the regions kernel image")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--solidity", type=float, default=0.3)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    fails = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'ok  ' if ok else 'FAIL'}] {name}"
              + (f" ({detail})" if detail else ""), flush=True)
        if not ok:
            fails += 1

    t0 = time.time()
    k = Kernel(ROOT / "kernel", profile="regions")
    if not args.no_build:
        k.build(profile="regions")
    k.load()
    try:
        abi, mask = k.kernel_info()
        expected = module_mask("regions")
        required = MODULE_BITS["layers"] | MODULE_BITS["morton"] | \
            MODULE_BITS["regions"]
        check("regions profile mask/modules",
              abi == 1 and mask == expected and (mask & required) == required
              and "regions" in (k.modules or frozenset()),
              f"abi={abi} mask=0x{mask:x} expected=0x{expected:x} "
              f"modules={sorted(k.modules or ())}")

        check("wrapper interface/constants",
              MODE == "regions" and PRESETS == ("hills", "caverns")
              and DEFAULT_PRESET == "hills")

        seed = args.seed
        solidity = args.solidity
        all_chunks = {}
        for preset in PRESETS:
            w = World(k, seed=seed, preset=preset, solidity=solidity)
            chunks = {}
            for c in CHUNK_COORDS:
                vox = w.generate_chunk(c)
                chunks[c] = vox.copy()
                vals = {int(v) for v in np.unique(vox)}
                meta = w.last_meta or {}
                meta_ok = (
                    {"mode", "format", "csg_preset", "regions", "edges",
                     "relax_updates", "solid_voxels"} <= set(meta)
                    and meta["mode"] == MODE and meta["format"] == "morton"
                    and meta["csg_preset"] == preset
                    and int(meta["regions"]) > 0 and int(meta["edges"]) > 0
                    and int(meta["relax_updates"]) > 0
                    and int(meta["solid_voxels"]) == int(np.count_nonzero(vox))
                )
                ok = (vox.shape == (16, 16, 16) and vox.dtype == np.uint8
                      and bool(np.any(vox != 0))
                      and vals <= ALLOWED_MATERIALS and meta_ok)
                check(f"{preset} chunk {c}: non-empty/materials/meta", ok,
                      f"solid={int(np.count_nonzero(vox))} "
                      f"materials={sorted(vals)} meta={meta}")

                # Output layer 6 must hold exactly this chunk's Morton voxels.
                st, found, back = k.morton_extract_chunk(6, *c)
                ext_ok = (
                    st == 0 and found == int(np.count_nonzero(vox))
                    and np.array_equal(back, vox)
                )
                check(f"{preset} chunk {c}: morton_extract_chunk(6) match",
                      ext_ok, f"found={found} nonzero="
                      f"{int(np.count_nonzero(vox))}")

            all_chunks[preset] = chunks

            # Determinism on repeat + payload layout.
            c0 = CHUNK_COORDS[0]
            again = w.generate_chunk(c0)
            det_ok = bool(np.array_equal(again, chunks[c0]))
            check(f"{preset} determinism on repeat", det_ok)
            payload = w.payload(c0)
            flat = np.ascontiguousarray(chunks[c0]).reshape(-1).tobytes()
            check(f"{preset} payload bytes/layout", len(payload) == 4096
                  and payload == flat)

            # Graph lives in structs 2/3/5 and output in 6; reset clears all.
            before = k.layer_stats()
            graph_ok = (before[1] > 0 and before[2] > 0 and before[4] > 0
                        and before[5] > 0)
            check(f"{preset} graph/output structures populated", graph_ok,
                  f"stats={before}")
            rc = w.clear()
            after = k.layer_stats()
            cleared_ok = rc == 0 and all(int(v) == 0 for v in after)
            check(f"{preset} layer_clear(0) resets graph state", cleared_ok,
                  f"stats_after={after}")
            rebuilt = w.generate_chunk(c0)
            check(f"{preset} deterministic after reset",
                  np.array_equal(rebuilt, chunks[c0]))

        # Missing-module guard: regions image lacks the graph module.
        guard_ok = False
        try:
            k.graph_generate_chunk(0, 0, 0, seed, 0, 300)
        except KernelError as exc:
            guard_ok = "graph" in str(exc)
        check("missing-module guard on regions profile", guard_ok)

        # Cross-profile guard if another profile image happens to be built.
        other_profile = "morton"
        other_img = k.image_path(other_profile)
        if other_img.is_file():
            k2 = Kernel(ROOT / "kernel", profile=other_profile)
            k2.load()
            try:
                raised = False
                try:
                    k2.regions_generate_chunk(0, 0, 0, seed, 0, 300)
                except KernelError as exc:
                    raised = "regions" in str(exc)
                check("missing-module guard on another profile", raised)
            finally:
                k2.close()
        else:
            # Simulate the module set of a non-regions profile without loading
            # a second image: the wrapper's module guard must reject the call.
            k2 = Kernel(ROOT / "kernel", profile=other_profile)
            k2.modules = frozenset({"layers", "morton"})
            raised = False
            try:
                k2.regions_generate_chunk(0, 0, 0, seed, 0, 300)
            except KernelError as exc:
                raised = "regions" in str(exc)
            check("missing-module guard on another profile", raised,
                  "simulated morton module set (no second image built)")

        # Adjacent-chunk seam stats (informational; fail only if severe).
        total_mism = 0
        total_vox = 0
        severe = False
        for preset in PRESETS:
            w = World(k, seed=seed, preset=preset, solidity=solidity)
            chunks = all_chunks[preset]
            for a, b in SEAM_PAIRS:
                va = chunks.get(a)
                vb = chunks.get(b)
                if va is None:
                    va = w.generate_chunk(a)
                    chunks[a] = va.copy()
                if vb is None:
                    vb = w.generate_chunk(b)
                    chunks[b] = vb.copy()
                fa, fb = _faces(a, b, va, vb)
                mism = int(np.count_nonzero(fa != fb))
                frac = mism / float(fa.size)
                total_mism += mism
                total_vox += int(fa.size)
                if frac > SEAM_SEVERE_FRACTION:
                    severe = True
                # Solo chunk must match the paired chunk bit-exactly (our
                # region window is globally deterministic).
                w_solo = World(k, seed=seed, preset=preset, solidity=solidity)
                solo = w_solo.generate_chunk(b)
                indep = bool(np.array_equal(solo, vb))
                check(f"{preset} chunk independence {a}->{b}", indep)
                print(f"[info] seam {preset} {a}->{b}: direct face mismatch "
                      f"{mism}/{fa.size} ({frac:.3%}), solid "
                      f"{int(np.count_nonzero(va))}/{int(np.count_nonzero(vb))}",
                      flush=True)
        frac_all = total_mism / max(total_vox, 1)
        print(f"[info] aggregate adjacent-face mismatch: {total_mism}/"
              f"{total_vox} ({frac_all:.3%})", flush=True)
        check("seams not severe", not severe,
              f"aggregate={frac_all:.3%} threshold={SEAM_SEVERE_FRACTION:.0%}")
    finally:
        k.close()

    dt = time.time() - t0
    print(f"\n{'FAILED' if fails else 'PASSED'}: {fails} failure(s) "
          f"in {dt:.1f}s", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
