"""Verify kernel profiles, module masks, minimal-image parity and reloads."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "world-server"))

from wfc3d import canopy
from wfc3d.gpc import Kernel, KernelError
from wfc3d.layers import LayeredWorld
from wfc3d.profiles import (
    MODULE_BITS, PROFILE_MODULES, PROFILE_NAMES, module_mask, profile_for,
)
from wfc3d.tileset import get as get_tileset
from wfc3d.world import World


def check_masks() -> int:
    fails = 0
    for profile in PROFILE_NAMES:
        k = Kernel(ROOT / "kernel", profile=profile)
        k.load()
        try:
            abi, mask = k.kernel_info()
            expected = module_mask(profile)
            ok = mask == expected
            print(f"profile {profile:14s} mask=0x{mask:02x} "
                  f"expected=0x{expected:02x} ok={ok}", flush=True)
            if not ok:
                fails += 1
        finally:
            k.close()
    return fails


def check_guards() -> int:
    k = Kernel(ROOT / "kernel", profile="primitives")
    k.load()
    fails = 0
    try:
        for name, fn in (
            ("generate_chunk", lambda: k.generate_chunk(0, 0, 0, 1,
                                                         np.zeros(512))),
            ("canopy_mask", lambda: k.canopy_mask(0, 0, 0, 1)),
            ("layer_prune", lambda: k.layer_prune(6)),
            ("morton_emit_chunk",
             lambda: k.morton_emit_chunk(0, 0, 0, 1, 0, 0)),
            ("morton_extract_chunk",
             lambda: k.morton_extract_chunk(2, 0, 0, 0)),
            ("morton_generate_chunk",
             lambda: k.morton_generate_chunk(0, 0, 0, 1, 0, 0)),
        ):
            try:
                fn()
            except KernelError:
                print(f"missing-module guard {name}: ok", flush=True)
            else:
                print(f"missing-module guard {name}: FAILED (call allowed)",
                      flush=True)
                fails += 1
    finally:
        k.close()
    return fails


def check_wfc() -> int:
    ts = get_tileset("caves")
    seed = 7
    fails = 0
    for profile, field, use_canopy in (
            ("full", "uniform", False), ("wfc", "uniform", False),
            ("full", "plateaus", True), ("wfc_canopy", "plateaus", True)):
        k = Kernel(ROOT / "kernel", profile=profile)
        k.load()
        try:
            k.init_tileset(ts)
            world = World(k, ts, seed=seed, field=field, max_chunks=50,
                          use_canopy=use_canopy)
            chunk = world.generate((0, 0, 0))
            data = chunk.tiles.astype(np.uint8).tobytes()
            if profile == "full":
                if not use_canopy:
                    ref_uniform = data
                else:
                    ref_canopy = data
                    mask = k.canopy_mask(0, 0, 0, seed)
                    ref_mask = canopy.pack_mask(
                        canopy.compute_codes(0, 0, 0, seed))
                    ok = bool(np.array_equal(mask, ref_mask))
                    print(f"canopy_mask full: ok={ok}", flush=True)
                    if not ok:
                        fails += 1
            else:
                ref = ref_uniform if not use_canopy else ref_canopy
                ok = data == ref
                print(f"wfc parity {profile}: ok={ok}", flush=True)
                if not ok:
                    fails += 1
        finally:
            k.close()
    # canopy_mask on the minimal canopy image
    k = Kernel(ROOT / "kernel", profile="wfc_canopy")
    k.load()
    try:
        got = k.canopy_mask(0, 0, 0, seed)
        exp = canopy.pack_mask(canopy.compute_codes(0, 0, 0, seed))
        ok = bool(np.array_equal(got, exp))
        print(f"canopy_mask wfc_canopy: ok={ok}", flush=True)
        if not ok:
            fails += 1
    finally:
        k.close()
    return fails


def _layers_payload(profile: str, mode: str, field: str, preset: str,
                    canopy: bool = False) -> bytes:
    ts = get_tileset("grove")
    k = Kernel(ROOT / "kernel", profile=profile)
    k.load()
    try:
        if "wfc" in PROFILE_MODULES[profile]:
            k.init_tileset(ts)
        lw = LayeredWorld(
            k, ts, seed=20260214, field=field, mode=mode,
            use_wfc=(mode == "hybrid"), use_canopy=canopy,
            csg_preset=preset,
        )
        lw.generate_chunk((0, 0, 0))
        return lw.payload((0, 0, 0))
    finally:
        k.close()


def check_layers() -> int:
    fails = 0
    cases = (
        ("hybrid", "hybrid", "uniform", "garden", False),
        ("hybrid_canopy", "hybrid", "plateaus", "garden", True),
        ("primitives", "primitives", "plateaus", "garden", False),
        ("primitives_canopy", "primitives", "plateaus", "garden", True),
        ("primitives", "primitives", "plateaus", "spires", False),
        ("primitives", "primitives", "plateaus", "caverns", False),
        ("primitives", "primitives", "plateaus", "crystals", False),
        ("pruned", "pruned", "plateaus", "lattice", False),
        ("pruned_canopy", "pruned", "plateaus", "lattice", True),
        ("pruned", "pruned", "plateaus", "roots", False),
        ("pruned", "pruned", "plateaus", "coral", False),
        ("pruned", "pruned", "plateaus", "ruins", False),
    )
    for profile, mode, field, preset, canopy in cases:
        ref = _layers_payload("full", mode, field, preset, canopy)
        got = _layers_payload(profile, mode, field, preset, canopy)
        ok = got == ref
        print(f"layers parity {profile} ({mode}/{field}/{preset}/canopy={canopy}): "
              f"ok={ok}", flush=True)
        if not ok:
            fails += 1
    return fails


def check_generator_reload() -> int:
    from world_server.generator import GpcGenerator

    ts = get_tileset("grove")
    fails = 0
    gen = GpcGenerator(
        ts, kernel_dir=ROOT / "kernel", device=None, build=False,
        seed=20260214, field="plateaus", field_args={"solidity": 0.3},
        canopy=True, attempts=1, lnh_chunks=100, mode="wfc",
        csg_preset="garden",
    )
    try:
        if gen.profile != "wfc_canopy":
            print(f"initial profile: FAILED {gen.profile}", flush=True)
            fails += 1
        payload, _ = gen.generate((0, 0, 0))
        if len(payload) != 512:
            print(f"wfc payload length: FAILED {len(payload)}", flush=True)
            fails += 1
        old_gpc = gen.kernel.gpc
        gen.reconfigure(
            ts, seed=99, field="plateaus", field_args={"solidity": 0.3},
            canopy=True, attempts=1, lnh_chunks=100, mode="wfc",
            csg_preset="spires",
        )
        same_image = gen.kernel.gpc is old_gpc
        print(f"same-profile reconfigure keeps image: ok={same_image}", flush=True)
        if not same_image:
            fails += 1

        for mode, field, canopy, preset, expected in (
            ("primitives", "plateaus", False, "spires", "primitives"),
            ("primitives", "plateaus", True, "spires", "primitives_canopy"),
            ("pruned", "plateaus", False, "lattice", "pruned"),
            ("pruned", "plateaus", True, "lattice", "pruned_canopy"),
            ("pruned", "plateaus", False, "roots", "pruned"),
            ("hybrid", "plateaus", True, "crystals", "hybrid_canopy"),
            ("wfc", "uniform", False, "garden", "wfc"),
        ):
            gen.reconfigure(
                ts, seed=99, field=field, field_args={"solidity": 0.3},
                canopy=canopy, attempts=1, lnh_chunks=100, mode=mode,
                csg_preset=preset,
            )
            payload, _ = gen.generate((1, 0, 0))
            want = 512 if mode == "wfc" else 4096
            ok = gen.profile == expected and len(payload) == want
            print(f"reload {mode}/{field}/canopy={canopy}: "
                  f"profile={gen.profile} len={len(payload)} ok={ok}",
                  flush=True)
            if not ok:
                fails += 1
    finally:
        gen.close()
    return fails


def check_morton_profiles() -> int:
    fails = 0
    ok = profile_for("fields", "hills", format="morton") == "morton"
    print(f"profile_for morton format: ok={ok}", flush=True)
    if not ok:
        fails += 1
    try:
        profile_for("fields", "hills", format="bogus")
    except ValueError:
        print("profile_for bad format guard: ok", flush=True)
    else:
        print("profile_for bad format guard: FAILED (no error)", flush=True)
        fails += 1
    return fails


def main() -> int:
    fails = 0
    fails += check_masks()
    fails += check_morton_profiles()
    fails += check_guards()
    fails += check_wfc()
    fails += check_layers()
    fails += check_generator_reload()
    print("OK" if not fails else f"FAILED ({fails})", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
