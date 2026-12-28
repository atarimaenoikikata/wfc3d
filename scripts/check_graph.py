#!/usr/bin/env python3
"""Focused local check for the A-minimal graph-native terrain generator.

Run against gpc-emu, e.g.:

    LD_LIBRARY_PATH=$PWD/gpc-emu/target/release python3 scripts/check_graph.py

The script builds/loads the ``graph`` kernel profile, checks the module mask,
generates a few chunks with both presets (including negative coordinates),
checks determinism, payload layout, ``morton_extract_chunk(6, ...)`` parity,
persistent graph growth and ``layer_clear(0)`` reset, then verifies that a
profile without the ``graph`` module is rejected by the Python wrapper.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d.gpc import Kernel, KernelError
from wfc3d.graph_a import DEFAULT_PRESET, MODE, PRESETS, World
from wfc3d.morton import (
    MAT_BARK, MAT_CHALK, MAT_GRASS, MAT_MOSS, MAT_STONE,
)
from wfc3d.profiles import ABI_VERSION, PROFILE_MODULES, module_mask

ALLOWED_MATS = {0, MAT_STONE, MAT_GRASS, MAT_CHALK, MAT_MOSS, MAT_BARK}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true",
                        help="do not rebuild the kernel profiles before loading")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--solidity", type=float, default=0.3)
    args = parser.parse_args(argv)

    fails = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        status = "ok  " if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{status}] {name}{suffix}", flush=True)
        if not ok:
            fails += 1

    # -- build / load graph profile ----------------------------------------
    k = Kernel(ROOT / "kernel", profile="graph")
    if not args.no_build:
        k.build(profile="graph")
    k.load()
    abi, mask = k.kernel_info()
    expected_mask = module_mask("graph")
    check("graph profile ABI/mask/modules",
          abi == ABI_VERSION and mask == expected_mask
          and k.modules == PROFILE_MODULES["graph"],
          f"abi={abi} mask={mask:#x} modules={sorted(k.modules or [])}")

    seed = args.seed
    solidity = args.solidity

    # Chunks chosen to be non-empty for both presets on the default seed and
    # to cover negative coordinates plus a region-boundary neighbour.
    chunks = [(0, 0, 0), (-1, 0, 0), (0, 0, 1), (1, 0, 0), (3, 0, 0)]

    for preset in PRESETS:
        tag = f"{preset}"
        w = World(k, seed=seed, preset=preset, solidity=solidity)
        status = w.clear()
        stats0 = k.layer_stats()
        check(f"{tag}: layer_clear(0) clears graph/output",
              status == 0 and all(v == 0 for v in stats0),
              f"stats={stats0}")

        base = w.generate_chunk((0, 0, 0))
        nz = int(np.count_nonzero(base))
        mats = sorted(int(v) for v in np.unique(base))
        check(f"{tag}: chunk (0,0,0) shape/dtype/non-empty",
              base.shape == (16, 16, 16) and base.dtype == np.uint8
              and nz > 0, f"nonzero={nz} mats={mats}")
        check(f"{tag}: valid material ids",
              all(v in ALLOWED_MATS for v in mats), f"mats={mats}")
        meta = w.last_meta or {}
        check(f"{tag}: last_meta keys/values",
              meta.get("mode") == MODE and meta.get("format") == "morton"
              and meta.get("csg_preset") == preset
              and all(isinstance(meta.get(key), int) and meta.get(key) >= 0
                      for key in ("nodes", "edges", "lookups")),
              f"meta={meta}")

        # Determinism on repeat with the persistent graph cache warm.
        base2 = w.generate_chunk((0, 0, 0))
        check(f"{tag}: deterministic repeat", np.array_equal(base, base2))

        # Payload layout.
        payload = w.payload((0, 0, 0))
        flat = np.ascontiguousarray(base).reshape(-1).tobytes()
        check(f"{tag}: payload length/layout (4096)",
              len(payload) == 4096 and payload == flat
              and payload[0] == int(base[0, 0, 0])
              and payload[15 * 256 + 15 * 16 + 15] == int(base[15, 15, 15]))

        # Output layer 6 contains exactly the requested chunk's Morton voxels.
        st, found, vox = k.morton_extract_chunk(6, 0, 0, 0)
        check(f"{tag}: morton_extract_chunk(6) matches returned chunk",
              st == 0 and found == nz and np.array_equal(vox, base),
              f"status={st} found={found} nonzero={nz}")

        # Persistent graph grows lazily and is not wiped per chunk request.
        stats_prev = k.layer_stats()
        gen_chunks = {}
        ok_persist = True
        ok_chunks = True
        detail_chunks = []
        for c in chunks[1:]:
            v = w.generate_chunk(c)
            gen_chunks[c] = v
            c_nz = int(np.count_nonzero(v))
            c_mats = sorted(int(x) for x in np.unique(v))
            if c_nz <= 0 or not all(x in ALLOWED_MATS for x in c_mats):
                ok_chunks = False
            detail_chunks.append(f"{c}:{c_nz}")
            stats_now = k.layer_stats()
            # structures 2..4 (nodes/edges/index) must not shrink; frontier and
            # scratch stay empty; output layer 6 holds only the latest chunk.
            if (stats_now[1] < stats_prev[1] or
                    stats_now[2] < stats_prev[2] or
                    stats_now[3] < stats_prev[3] or
                    stats_now[4] != 0 or stats_now[6] != 0 or
                    stats_now[5] != c_nz):
                ok_persist = False
            stats_prev = stats_now
        check(f"{tag}: negative/other chunks non-empty & valid",
              ok_chunks, " ".join(detail_chunks))
        check(f"{tag}: persistent graph retained across requests",
              ok_persist and stats_prev[1] > 0 and stats_prev[2] > 0
              and stats_prev[3] > 0,
              f"stats={stats_prev}")

        # Clear resets persistent graph and regenerating is bit-identical.
        w.clear()
        stats_cleared = k.layer_stats()
        again = w.generate_chunk((0, 0, 0))
        check(f"{tag}: layer_clear resets persistent graph",
              all(v == 0 for v in stats_cleared)
              and np.array_equal(base, again),
              f"stats_after_clear={stats_cleared}")

        # Order/neighbour independence: generate a region-boundary chunk first,
        # then the base chunk; the base chunk must match the solo result.
        w.clear()
        w.generate_chunk((1, 0, 0))
        base_after = w.generate_chunk((0, 0, 0))
        check(f"{tag}: neighbor-order determinism",
              np.array_equal(base, base_after))

        # Informational adjacent-chunk face stats (faces are disjoint voxel
        # planes, so compare occupancy/material transitions across the seam).
        seams = []
        worst_occ = 0.0
        for axis, delta in ((0, (1, 0, 0)), (1, (0, 1, 0)),
                            (2, (0, 0, 1))):
            nb_c = (delta[0], delta[1], delta[2])
            if axis == 0:
                fa, fb = base[15, :, :], w.generate_chunk(nb_c)[0, :, :]
            elif axis == 1:
                fa, fb = base[:, 15, :], w.generate_chunk(nb_c)[:, 0, :]
            else:
                fa, fb = base[:, :, 15], w.generate_chunk(nb_c)[:, :, 0]
            occ = float(np.mean((fa != 0) != (fb != 0)))
            mat = float(np.mean(fa != fb))
            worst_occ = max(worst_occ, occ)
            seams.append(f"axis{axis}:occ={occ:.3f},mat={mat:.3f}")
        check(f"{tag}: adjacent-chunk seam stats (informational, severe only)",
              worst_occ <= 0.5,
              " ".join(seams))

        w.clear()

    # -- missing-module guard on a profile without ``graph`` ---------------
    k.close()
    km = Kernel(ROOT / "kernel", profile="morton")
    if not km.image_path().is_file():
        if args.no_build:
            print("[skip] missing-module guard (morton profile not built)",
                  flush=True)
        else:
            km.build(profile="morton")
    if km.image_path().is_file():
        km.load()
        guarded = False
        err_msg = ""
        try:
            World(km, seed=seed, preset=DEFAULT_PRESET).generate_chunk((0, 0, 0))
        except KernelError as exc:
            guarded = True
            err_msg = str(exc)
        except Exception as exc:  # noqa: BLE001
            err_msg = f"wrong exception: {exc!r}"
        check("missing-module guard raises KernelError",
              guarded and "graph" in err_msg, err_msg)
        km.close()

    print(f"\n{'FAILED' if fails else 'PASSED'}: {fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
