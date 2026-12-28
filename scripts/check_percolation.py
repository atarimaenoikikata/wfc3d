#!/usr/bin/env python3
"""Focused checks for the percolation (C) Morton generator on gpc-emu/GPC.

Runs the ``percolation`` kernel profile and verifies:
  * profile module mask/bits (layers + morton + perc);
  * both presets (caverns, channels) on positive and negative chunks;
  * non-empty output, valid material ids, payload layout and last_meta;
  * determinism on repeat (including after generating another chunk);
  * struct 6 (S_FINAL) Morton extraction matches the returned chunk and is
    replaced (not accumulated) on every request;
  * missing-module guard on another profile raises KernelError;
  * adjacent-chunk seam statistics (informational; only severe failure fails).

Local emu usage:
    LD_LIBRARY_PATH=$PWD/gpc-emu/target/release python3 scripts/check_percolation.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Local worktree convenience: gpc64io may live in the main repo root when
# running from a linked git worktree (it is gitignored).
try:
    import gpc64io  # noqa: F401
except ImportError:
    try:
        common = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
            text=True, stderr=subprocess.DEVNULL).strip()
        cpath = Path(common)
        if not cpath.is_absolute():
            cpath = (ROOT / cpath).resolve()
        main_root = cpath.parent
        if (main_root / "gpc64io").is_dir():
            sys.path.append(str(main_root))
    except Exception:
        pass

from wfc3d.gpc import Kernel, KernelError
from wfc3d.percolation import DEFAULT_PRESET, MODE, PRESETS, World
from wfc3d.profiles import (
    MODULE_BITS, PROFILE_MODULES, module_mask, modules_from_mask,
)

VALID_MATERIALS = {0, 1, 3, 4, 5, 7}


def face_stats(a: np.ndarray, b: np.ndarray):
    """Adjacent +X chunk pair statistics: A x=15 face vs B x=0 face."""
    fa = (a[15, :, :] != 0)
    fb = (b[0, :, :] != 0)
    diff = float(np.mean(fa != fb))
    both_solid = int((fa & fb).sum())
    both_air = int((~fa & ~fb).sum())
    return {
        "diff": diff,
        "solid_a": int(fa.sum()),
        "solid_b": int(fb.sum()),
        "both_solid": both_solid,
        "both_air": both_air,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true",
                        help="skip building the percolation kernel image")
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

    check("interface constants",
          MODE == "percolation" and PRESETS == ("caverns", "channels")
          and DEFAULT_PRESET == "caverns")

    k = Kernel(ROOT / "kernel", profile="percolation")
    if not args.no_build:
        k.build(profile="percolation")
    try:
        k.load()
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] load percolation profile: {exc}", flush=True)
        return 1

    try:
        abi, mask = k.kernel_info()
        expected = module_mask("percolation")
        expected_mods = PROFILE_MODULES["percolation"]
        bits_ok = (
            (mask & MODULE_BITS["perc"]) != 0
            and (mask & MODULE_BITS["morton"]) != 0
            and (mask & MODULE_BITS["layers"]) != 0
            and (mask & MODULE_BITS["graph"]) == 0
            and (mask & MODULE_BITS["regions"]) == 0
            and (mask & MODULE_BITS["wfc"]) == 0
        )
        check("profile mask/module bits",
              mask == expected and bits_ok
              and modules_from_mask(mask) == expected_mods
              and k.modules == expected_mods,
              f"abi={abi} mask=0x{mask:x} modules={sorted(k.modules or ())}")

        chunks = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (-1, 0, 0), (-2, 0, 0)]
        cache = {}
        for preset in PRESETS:
            world = World(k, seed=args.seed, preset=preset,
                          solidity=args.solidity)
            tag = f"{preset}"
            for c in chunks:
                try:
                    vox = world.generate_chunk(c)
                except Exception as exc:  # noqa: BLE001
                    check(f"{tag} chunk {c} generate", False, str(exc))
                    continue
                cache[(preset, c)] = vox.copy()
                meta = world.last_meta or {}
                meta_ok = (
                    meta.get("mode") == MODE
                    and meta.get("format") == "morton"
                    and meta.get("csg_preset") == preset
                    and int(meta.get("open_cells", 0)) > 0
                    and int(meta.get("visited_cells", 0)) > 0
                    and int(meta.get("visited_cells", 0))
                    <= int(meta.get("open_cells", 0))
                    and int(meta.get("searches", 0)) > 0
                )
                vals = np.unique(vox)
                mats_ok = all(int(v) in VALID_MATERIALS for v in vals)
                nonempty = bool(np.any(vox != 0))
                shape_ok = vox.shape == (16, 16, 16) and vox.dtype == np.uint8
                pay = world.payload(c)
                pay_ok = (
                    len(pay) == 4096
                    and pay == np.ascontiguousarray(vox).reshape(-1).tobytes()
                )
                st, found, ext = k.morton_extract_chunk(6, *c)
                nz = int(np.count_nonzero(vox))
                extract_ok = (
                    st == 0 and found == nz and np.array_equal(ext, vox)
                )
                # Struct 6 is cleared/replaced per request: its record count
                # equals this chunk's solid voxel count, not an accumulation.
                lstat = k.layer_stats()
                struct6_ok = int(lstat[5]) == nz
                check(
                    f"{tag} chunk {c}",
                    shape_ok and nonempty and mats_ok and meta_ok and pay_ok
                    and extract_ok and struct6_ok,
                    f"solid={nz} open={meta.get('open_cells')} "
                    f"visited={meta.get('visited_cells')} "
                    f"searches={meta.get('searches')} "
                    f"mats={vals.tolist()} "
                    f"extract={'ok' if extract_ok else 'BAD'} "
                    f"struct6={lstat[5]}",
                )

            # Determinism: repeat the first chunk after generating others in
            # between (also exercises per-request scratch/output clearing).
            rep_world = World(k, seed=args.seed, preset=preset,
                              solidity=args.solidity)
            rep = rep_world.generate_chunk(chunks[0])
            rep_meta = dict(rep_world.last_meta or {})
            rep2_world = World(k, seed=args.seed, preset=preset,
                               solidity=args.solidity)
            rep2 = rep2_world.generate_chunk(chunks[0])
            rep2_meta = dict(rep2_world.last_meta or {})
            det_ok = (
                np.array_equal(rep, cache[(preset, chunks[0])])
                and np.array_equal(rep2, cache[(preset, chunks[0])])
                and rep_meta == rep2_meta
            )
            check(f"{tag} determinism on repeat", det_ok)

        # Seam statistics: within-region pair (0,1) and cross-region pair
        # (1,2) on the x axis, plus negative-coordinate within-region pair
        # (-1,-2).  Informational, except severe discontinuity.
        for preset in PRESETS:
            for label, a, b in (
                ("same-region", (0, 0, 0), (1, 0, 0)),
                ("cross-region", (1, 0, 0), (2, 0, 0)),
                ("neg-same-region", (-2, 0, 0), (-1, 0, 0)),
            ):
                if (preset, a) not in cache or (preset, b) not in cache:
                    continue
                st = face_stats(cache[(preset, a)], cache[(preset, b)])
                detail = (
                    f"diff={st['diff']:.3f} solidA={st['solid_a']} "
                    f"solidB={st['solid_b']} both_solid={st['both_solid']} "
                    f"both_air={st['both_air']}"
                )
                severe = label != "cross-region" and st["diff"] > 0.85
                check(f"{preset} seam {label} {a}->{b}", not severe, detail)

        # Missing-module guard on another profile.  Load a real other image
        # when it is already built; otherwise test the profile module gate
        # directly (the guard fires before any device I/O).
        k.close()
        other = Kernel(ROOT / "kernel", profile="morton")
        other_img = other.image_path("morton")
        guard_ok = False
        if other_img.is_file() and other_img.stat().st_size > 0:
            try:
                other.load()
                try:
                    other.perc_generate_chunk(0, 0, 0, 1, 0, 300)
                except KernelError:
                    guard_ok = True
            finally:
                other.close()
            mode = "loaded morton image"
        else:
            other.modules = PROFILE_MODULES["morton"]
            try:
                other.perc_generate_chunk(0, 0, 0, 1, 0, 300)
            except KernelError:
                guard_ok = True
            mode = "profile module gate (morton image not built)"
        check("missing-module guard raises KernelError", guard_ok, mode)
    finally:
        k.close()

    print(f"\n{'FAILED' if fails else 'PASSED'}: {fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
