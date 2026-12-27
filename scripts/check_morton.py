#!/usr/bin/env python3
"""CPU checks for the Morton key library and bit-exact reference generator.

Default run is local/CPU-only (no GPC or anywidget needed).  Pass ``--kernel``
(or set ``WFC_MORTON_KERNEL=1``) to also compare ``MortonWorld`` against the
reference on a loaded GPC/emu kernel; if no kernel/device is available that
part is skipped with a message.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d import morton
from wfc3d.morton import (
    CHUNK_VOX, MORTON_BIAS, MORTON_BITS, MORTON_MODES, MORTON_PRESET_INDEX,
    MORTON_PRESETS_BY_MODE, MAT_BARK, MAT_CHALK, MAT_GRASS, MAT_MOSS,
    MAT_STONE, MortonWorld, chunk_base, chunk_range, decode_voxel_key,
    default_morton_preset, generate_chunk, generate_payload, local_morton,
    mode_index, morton3, morton_presets_for_mode, preset_index, unmorton_local,
    voxel_key,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", action="store_true",
                        help="also compare against a loaded GPC/emu kernel")
    parser.add_argument("--build", action="store_true",
                        help="build the morton kernel image before loading")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    fails = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        status = "ok  " if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{status}] {name}{suffix}", flush=True)
        if not ok:
            fails += 1

    # -- API constants / helpers --------------------------------------------
    check("constants",
          MORTON_BITS == 20 and MORTON_BIAS == (1 << 19)
          and CHUNK_VOX == 16 and MORTON_MODES == ("fields", "csg")
          and MORTON_PRESETS_BY_MODE == {
              "fields": ("hills", "caverns"),
              "csg": ("garden", "spires"),
          }
          and MORTON_PRESET_INDEX == {
              "fields": {"hills": 0, "caverns": 1},
              "csg": {"garden": 0, "spires": 1},
          })
    check("mode/preset helpers",
          morton_presets_for_mode("fields") == ("hills", "caverns")
          and default_morton_preset("fields") == "hills"
          and default_morton_preset("csg") == "garden"
          and mode_index("fields") == 0 and mode_index("csg") == 1
          and preset_index("fields", "caverns") == 1
          and preset_index("csg", "spires") == 1)

    def raises_value_error(fn) -> bool:
        try:
            fn()
        except ValueError:
            return True
        except Exception:
            return False
        return False

    check("invalid mode/preset raise ValueError",
          raises_value_error(lambda: mode_index("nope"))
          and raises_value_error(lambda: preset_index("fields", "garden"))
          and raises_value_error(lambda: preset_index("nope", "hills"))
          and raises_value_error(lambda: morton_presets_for_mode("nope"))
          and raises_value_error(lambda: default_morton_preset("nope")))

    # -- Morton spread / unspread -------------------------------------------
    spread_ok = True
    for i in range(MORTON_BITS):
        if morton3(1 << i, 0, 0) != (1 << (3 * i)):
            spread_ok = False
        if morton3(0, 1 << i, 0) != (1 << (3 * i + 1)):
            spread_ok = False
        if morton3(0, 0, 1 << i) != (1 << (3 * i + 2)):
            spread_ok = False
    spread_ok = (
        spread_ok
        and morton3(0, 0, 0) == 0
        and morton3(1, 1, 1) == 7
        and morton3(3, 0, 0) == 9
        and morton3(0, 3, 0) == 18
        and morton3(0, 0, 3) == 36
        and morton3(3, 3, 3) == 63
        and morton3(0b1011, 0b0110, 0b0001, bits=4) == 669
        and morton3((1 << 20) - 1, (1 << 20) - 1, (1 << 20) - 1) == (1 << 60) - 1
        and raises_value_error(lambda: morton3(-1, 0, 0))
        and raises_value_error(lambda: morton3(0, 1 << 20, 0))
    )
    check("morton3 bit spread", spread_ok)

    local_ok = True
    for m in range(CHUNK_VOX ** 3):
        lx, ly, lz = unmorton_local(m)
        if not (0 <= lx < 16 and 0 <= ly < 16 and 0 <= lz < 16):
            local_ok = False
            break
        if local_morton(lx, ly, lz) != m:
            local_ok = False
            break
    for lx in range(16):
        for ly in range(16):
            for lz in range(16):
                if unmorton_local(local_morton(lx, ly, lz)) != (lx, ly, lz):
                    local_ok = False
    local_ok = (
        local_ok
        and raises_value_error(lambda: local_morton(16, 0, 0))
        and raises_value_error(lambda: unmorton_local(4096))
    )
    check("local_morton/unmorton_local roundtrip (4096)", local_ok)

    # -- voxel key roundtrip and chunk contiguous ranges --------------------
    corners = (-MORTON_BIAS, -MORTON_BIAS + 1, -1, 0, 1,
               MORTON_BIAS - 2, MORTON_BIAS - 1)
    roundtrip_ok = True
    for wx in corners:
        for wy in corners:
            for wz in corners:
                if decode_voxel_key(voxel_key(wx, wy, wz)) != (wx, wy, wz):
                    roundtrip_ok = False
    roundtrip_ok = (
        roundtrip_ok
        and raises_value_error(lambda: voxel_key(-MORTON_BIAS - 1, 0, 0))
        and raises_value_error(lambda: voxel_key(0, MORTON_BIAS, 0))
        and raises_value_error(lambda: voxel_key(0, 0, MORTON_BIAS))
        and raises_value_error(lambda: decode_voxel_key(-1))
    )
    check("voxel_key/decode_voxel_key roundtrip corners/negatives", roundtrip_ok)

    chunks_to_test = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, -1, 0),
                      (0, 0, -1), (3, -4, 5), (-2, 7, -9)]
    range_ok = True
    for c in chunks_to_test:
        base = chunk_base(*c)
        rng = chunk_range(*c)
        if base & 0xFFF != 0 or rng != (base, base + 4096):
            range_ok = False
    for c in ((0, 0, 0), (-1, -1, -1)):
        base = chunk_base(*c)
        cx, cy, cz = c
        keys = set()
        for lx in range(16):
            for ly in range(16):
                for lz in range(16):
                    k = voxel_key(cx * 16 + lx, cy * 16 + ly, cz * 16 + lz)
                    if k != base + local_morton(lx, ly, lz):
                        range_ok = False
                    keys.add(k)
        if keys != set(range(base, base + 4096)):
            range_ok = False
    check("chunk_base/chunk_range contiguous 4096 range", range_ok)

    # -- reference generator invariants -------------------------------------
    allowed = {0, MAT_STONE, MAT_GRASS, MAT_CHALK, MAT_MOSS, MAT_BARK}
    seed = args.seed
    solidity = 0.35
    for mode in MORTON_MODES:
        for preset in morton_presets_for_mode(mode):
            tag = f"{mode}/{preset}"
            c = (0, -1, 0)
            a = generate_chunk(*c, seed=seed, mode=mode, preset=preset,
                               solidity=solidity)
            b = generate_chunk(*c, seed=seed, mode=mode, preset=preset,
                               solidity=solidity)
            check(f"{tag} determinism",
                  a.shape == (16, 16, 16) and a.dtype == np.uint8
                  and np.array_equal(a, b))
            vals = np.unique(a)
            check(f"{tag} material ids allowed",
                  all(int(v) in allowed for v in vals),
                  f"values={vals.tolist()}")
            check(f"{tag} non-empty", bool(np.any(a != 0)))
            payload = generate_payload(*c, seed=seed, mode=mode, preset=preset,
                                       solidity=solidity)
            flat = np.ascontiguousarray(a).reshape(-1).tobytes()
            layout_ok = (
                len(payload) == 4096 and payload == flat
                and payload[0] == int(a[0, 0, 0])
                and payload[15 * 256 + 15 * 16 + 15] == int(a[15, 15, 15])
            )
            check(f"{tag} payload length/layout (4096)", layout_ok)

            # Negative chunk coordinates: same world-coordinate formulas.
            cneg = (-1, -1, 2)
            an = generate_chunk(*cneg, seed=seed, mode=mode, preset=preset,
                                solidity=solidity)
            bn = generate_chunk(*cneg, seed=seed, mode=mode, preset=preset,
                                solidity=solidity)
            check(f"{tag} negative-coord determinism",
                  np.array_equal(an, bn)
                  and bool(np.any(an != 0))
                  and all(int(v) in allowed for v in np.unique(an)))

            # Adjacent chunks partition world voxels (no overlapping face
            # voxels), so seam consistency means both boundary faces follow
            # the same world-coordinate material function.
            q = morton._solidity_q(solidity)
            cx, cy, cz = c
            x0, y0, z0 = cx * 16, cy * 16, cz * 16
            seam_ok = True
            for axis, delta in ((0, (1, 0, 0)), (1, (0, 1, 0)),
                                (2, (0, 0, 1))):
                nc = (cx + delta[0], cy + delta[1], cz + delta[2])
                nb = generate_chunk(*nc, seed=seed, mode=mode, preset=preset,
                                    solidity=solidity)
                if axis == 0:
                    face_a = a[15, :, :]
                    face_b = nb[0, :, :]
                    ref_a = np.array([[
                        morton._material_at(x0 + 15, y0 + ly, z0 + lz,
                                            mode, preset, seed, q)
                        for lz in range(16)] for ly in range(16)], dtype=np.uint8)
                    ref_b = np.array([[
                        morton._material_at(x0 + 16, y0 + ly, z0 + lz,
                                            mode, preset, seed, q)
                        for lz in range(16)] for ly in range(16)], dtype=np.uint8)
                elif axis == 1:
                    face_a = a[:, 15, :]
                    face_b = nb[:, 0, :]
                    ref_a = np.array([[
                        morton._material_at(x0 + lx, y0 + 15, z0 + lz,
                                            mode, preset, seed, q)
                        for lz in range(16)] for lx in range(16)], dtype=np.uint8)
                    ref_b = np.array([[
                        morton._material_at(x0 + lx, y0 + 16, z0 + lz,
                                            mode, preset, seed, q)
                        for lz in range(16)] for lx in range(16)], dtype=np.uint8)
                else:
                    face_a = a[:, :, 15]
                    face_b = nb[:, :, 0]
                    ref_a = np.array([[
                        morton._material_at(x0 + lx, y0 + ly, z0 + 15,
                                            mode, preset, seed, q)
                        for ly in range(16)] for lx in range(16)], dtype=np.uint8)
                    ref_b = np.array([[
                        morton._material_at(x0 + lx, y0 + ly, z0 + 16,
                                            mode, preset, seed, q)
                        for ly in range(16)] for lx in range(16)], dtype=np.uint8)
                if not (np.array_equal(face_a, ref_a)
                        and np.array_equal(face_b, ref_b)):
                    seam_ok = False
            check(f"{tag} seam faces match world-coordinate rule", seam_ok)

    # -- optional GPC/emu kernel parity -------------------------------------
    want_kernel = args.kernel or os.environ.get("WFC_MORTON_KERNEL", "") not in (
        "", "0", "false", "False")
    if want_kernel:
        check_kernel_parity(args, check)
    else:
        print("[skip] kernel parity (pass --kernel or set "
              "WFC_MORTON_KERNEL=1 to enable)", flush=True)

    print(f"\n{'FAILED' if fails else 'PASSED'}: {fails} failure(s)")
    return 1 if fails else 0


def check_kernel_parity(args, check) -> int:
    try:
        from wfc3d.gpc import Kernel
        k = Kernel(ROOT / "kernel", profile="morton")
        if args.build:
            k.build(profile="morton")
        k.load()
    except Exception as exc:  # noqa: BLE001 - no GPC/emu or profile not ready
        print(f"[skip] kernel parity: {exc}", flush=True)
        return 0
    try:
        if not hasattr(k, "morton_generate_chunk"):
            print("[skip] kernel parity: Kernel has no morton_generate_chunk",
                  flush=True)
            return
        seed = args.seed
        solidity = 0.35
        coords = [(0, -1, 0), (-1, -1, 2)]
        for mode in MORTON_MODES:
            for preset in morton_presets_for_mode(mode):
                world = MortonWorld(k, seed=seed, mode=mode, preset=preset,
                                    solidity=solidity)
                for c in coords:
                    tag = f"kernel parity {mode}/{preset} chunk {c}"
                    try:
                        got = world.generate_chunk(c)
                    except Exception as exc:  # noqa: BLE001
                        check(tag, False, str(exc))
                        continue
                    exp = generate_chunk(*c, seed=seed, mode=mode,
                                         preset=preset, solidity=solidity)
                    ok = (
                        got.shape == exp.shape and got.dtype == np.uint8
                        and np.array_equal(got, exp)
                    )
                    meta_ok = (
                        isinstance(world.last_meta, dict)
                        and {"emit_total", "final_count", "csg_cycles"}
                        <= set(world.last_meta)
                    )
                    pay_ok = world.payload(c) == generate_payload(
                        *c, seed=seed, mode=mode, preset=preset,
                        solidity=solidity)
                    check(tag, ok and meta_ok and pay_ok,
                          "" if ok else f"mismatches={int(np.count_nonzero(got != exp))}")
    finally:
        k.close()


if __name__ == "__main__":
    sys.exit(main())
