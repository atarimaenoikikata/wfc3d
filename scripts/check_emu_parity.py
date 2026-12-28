#!/usr/bin/env python3
"""Compare LNH worldgen between the real GPC and the gpc-emu shim.

Runs the world-server ``GpcGenerator`` in the LNH-heavy modes (``primitives``,
``pruned`` and ``hybrid``) on a deterministic set of chunks and records exact
SHA-256 hashes of every chunk's 4096-byte voxel payload plus the raw LNH layers
(BASE/TOP/CARVE/DETAIL/FINAL).  A snapshot generated on the real GPC can then
be compared with one generated through ``gpc-emu``; any difference in payload
or layer hashes is reported as a failure.

Examples:
    # On a machine with a real GPC (builds the kernel unless --no-build):
    python3 scripts/check_emu_parity.py --out /tmp/gpc.json

    # Locally through the gpc-emu shim:
    scripts/check_emu_parity_emu.sh --out /tmp/emu.json

    # Compare two snapshots without touching a GPC or the emulator:
    python3 scripts/check_emu_parity.py --compare-only /tmp/emu.json /tmp/gpc.json

    # Generate on the GPC and compare against a baseline in one run:
    python3 scripts/check_emu_parity.py --no-build --baseline /tmp/emu.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "world-server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# LNH-specific worldgen configurations.  ``csg_preset`` selects the primitive
# geometry emitted on the GPC; ``hybrid`` also exercises WFC+canopy -> LNH
# layers and hardware CSG composition.
DEFAULT_CONFIGS = {
    "primitives-garden": {
        "preset": "grove", "field": "plateaus",
        "mode": "primitives",
        "csg_preset": "garden",
    },
    "primitives-spires": {
        "preset": "grove", "field": "plateaus",
        "mode": "primitives",
        "csg_preset": "spires",
    },
    "primitives-caverns": {
        "preset": "grove", "field": "plateaus",
        "mode": "primitives",
        "csg_preset": "caverns",
    },
    "primitives-crystals": {
        "preset": "grove", "field": "plateaus",
        "mode": "primitives",
        "csg_preset": "crystals",
    },
    "pruned-lattice": {
        "preset": "grove", "field": "plateaus",
        "mode": "pruned",
        "csg_preset": "lattice",
    },
    "pruned-roots": {
        "preset": "grove", "field": "plateaus",
        "mode": "pruned",
        "csg_preset": "roots",
    },
    "pruned-coral": {
        "preset": "grove", "field": "plateaus",
        "mode": "pruned",
        "csg_preset": "coral",
    },
    "pruned-ruins": {
        "preset": "grove", "field": "plateaus",
        "mode": "pruned",
        "csg_preset": "ruins",
    },
    "hybrid-grove": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "hybrid",
        "csg_preset": "garden",
    },
}

# Deterministic chunk coordinates covering ground, tall/deep vertical ranges,
# the infinite-vertical sky cells / deep caverns, and the debris chunks with an
# empty DETAIL layer that used to break on real LNH set-operation quirks.
DEFAULT_COORDS = (
    (0, 0, 0),
    (0, 1, 0),
    (1, 0, 0),
    (0, 0, 1),
    (-2, 1, 0),
    (-2, 2, -2),
    (0, 3, 1),
    (0, -2, 0),
    (1, 1, 1),
    (1, 4, 1),    # first garden sky cell
    (1, 6, 1),    # first spires sky cell
    (1, 5, 1),    # first crystals sky cell
    (1, -20, 0),  # deep infinite caverns
    (1, 79, 1),   # high infinite pruned scaffold
)

LAYER_STRUCTS = (
    ("base", 2),
    ("top", 3),
    ("carve", 4),
    ("detail", 5),
    ("final", 6),
)
META_KEYS = ("tolerance", "attempts", "kept", "pruned", "csg_records")


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _array_hash(arr: np.ndarray) -> dict:
    data = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    return {
        "sha256": _sha256(data),
        "nonzero": len(data) - data.count(0),
    }


def _coord_key(c: tuple[int, int, int]) -> str:
    return f"{c[0]},{c[1]},{c[2]}"


def parse_coords(value: str | None) -> list[tuple[int, int, int]]:
    if not value:
        return list(DEFAULT_COORDS)
    coords: list[tuple[int, int, int]] = []
    for part in value.split(";"):
        part = part.strip()
        if not part:
            continue
        fields = [f.strip() for f in part.split(",")]
        if len(fields) != 3:
            raise SystemExit(f"bad coordinate {part!r}; expected x,y,z")
        try:
            coords.append(tuple(int(f) for f in fields))
        except ValueError as exc:
            raise SystemExit(f"bad coordinate {part!r}: {exc}") from exc
    if not coords:
        raise SystemExit("--coords must contain at least one x,y,z coordinate")
    return coords


def run_config(name: str, spec: dict, args, coords) -> dict:
    from wfc3d.tileset import get as get_tileset
    from world_server.generator import GpcGenerator

    tileset = get_tileset(spec["preset"])
    generator = GpcGenerator(
        tileset,
        kernel_dir=args.kernel_dir,
        device=args.device,
        build=not args.no_build,
        seed=args.seed,
        field=spec["field"],
        field_args={"solidity": args.solidity},
        canopy=spec.get("canopy", False),
        attempts=args.attempts,
        lnh_chunks=args.lnh_chunks,
        mode=spec["mode"],
        csg_preset=spec.get("csg_preset", "garden"),
    )
    chunks: dict[str, dict] = {}
    try:
        for coord in coords:
            payload, meta = generator.generate(coord)
            if not payload:
                raise RuntimeError(
                    f"{name}: empty payload for chunk {coord}")
            entry = {
                "payload_len": len(payload),
                "payload_sha256": _sha256(payload),
                "nonzero": len(payload) - payload.count(0),
                "meta": {
                    key: int(meta[key]) for key in META_KEYS if key in meta
                },
            }
            layers = generator.layers
            if layers is not None:
                layer_hashes = {}
                for layer_name, struct in LAYER_STRUCTS:
                    vox = layers.layer_voxels(struct, coord)
                    layer_hashes[layer_name] = _array_hash(vox)
                entry["layers"] = layer_hashes
            chunks[_coord_key(coord)] = entry
    finally:
        generator.close()
    return {
        "config": {
            "preset": spec["preset"],
            "field": spec["field"],
            "canopy": bool(spec.get("canopy", False)),
            "mode": spec["mode"],
            "csg_preset": spec.get("csg_preset", "garden"),
        },
        "chunks": chunks,
    }


def load_results(path: str) -> dict:
    if path == "-":
        return json.load(sys.stdin)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _entry_diffs(base_entry: dict, cur_entry: dict) -> list[str]:
    diffs: list[str] = []
    for key in ("payload_len", "payload_sha256", "nonzero", "meta"):
        if base_entry.get(key) != cur_entry.get(key):
            diffs.append(key)
    base_layers = base_entry.get("layers", {})
    cur_layers = cur_entry.get("layers", {})
    if base_layers != cur_layers:
        layer_names = sorted(set(base_layers) | set(cur_layers))
        changed = [
            name for name in layer_names
            if base_layers.get(name) != cur_layers.get(name)
        ]
        diffs.append("layers:" + ",".join(changed))
    return diffs


def compare_snapshots(baseline: dict, current: dict) -> int:
    base_label = baseline.get("label") or "baseline"
    cur_label = current.get("label") or "current"
    print(f"baseline: {base_label} ({len(baseline.get('configs', {}))} configs)")
    print(f"current:  {cur_label} ({len(current.get('configs', {}))} configs)")

    ok = True
    for field in ("version", "seed", "coords", "solidity", "attempts"):
        if baseline.get(field) != current.get(field):
            print(f"metadata mismatch: {field}: "
                  f"{baseline.get(field)!r} != {current.get(field)!r}")
            ok = False

    base_configs = baseline.get("configs", {})
    cur_configs = current.get("configs", {})
    all_names = sorted(set(base_configs) | set(cur_configs))
    total_chunks = 0
    bad_chunks = 0
    bad_configs = 0
    for name in all_names:
        if name not in base_configs or name not in cur_configs:
            side = "baseline" if name not in base_configs else "current"
            print(f"{name:22s} missing from {side}")
            ok = False
            bad_configs += 1
            continue
        base_cfg = base_configs[name]
        cur_cfg = cur_configs[name]
        if base_cfg.get("config") != cur_cfg.get("config"):
            print(f"{name:22s} config mismatch: "
                  f"{base_cfg.get('config')!r} != {cur_cfg.get('config')!r}")
            ok = False
            bad_configs += 1
            continue
        base_chunks = base_cfg.get("chunks", {})
        cur_chunks = cur_cfg.get("chunks", {})
        chunk_keys = sorted(set(base_chunks) | set(cur_chunks))
        total_chunks += len(chunk_keys)
        mismatched: list[tuple[str, list[str]]] = []
        for ck in chunk_keys:
            if ck not in base_chunks or ck not in cur_chunks:
                side = "baseline" if ck not in base_chunks else "current"
                mismatched.append((ck, [f"missing from {side}"]))
                continue
            diffs = _entry_diffs(base_chunks[ck], cur_chunks[ck])
            if diffs:
                mismatched.append((ck, diffs))
        if mismatched:
            ok = False
            bad_configs += 1
            bad_chunks += len(mismatched)
            print(f"{name:22s} chunks={len(chunk_keys):2d} "
                  f"MISMATCH {len(mismatched)}/{len(chunk_keys)}")
            for ck, diffs in mismatched[:5]:
                print(f"    {ck}: {', '.join(diffs)}")
                if "payload_sha256" in diffs:
                    print(f"      baseline {base_chunks[ck]['payload_sha256']} "
                          f"nonzero={base_chunks[ck]['nonzero']}")
                    print(f"      current  {cur_chunks[ck]['payload_sha256']} "
                          f"nonzero={cur_chunks[ck]['nonzero']}")
            if len(mismatched) > 5:
                print(f"    ... {len(mismatched) - 5} more")
        else:
            print(f"{name:22s} chunks={len(chunk_keys):2d} match")

    if ok:
        print(f"OK: {total_chunks} chunk(s) identical across "
              f"{len(all_names)} config(s)")
        return 0
    print(f"FAIL: {bad_chunks} chunk(s) differ across "
          f"{bad_configs} config(s)")
    return 1


def parse_args(argv=None):
    names = ", ".join(DEFAULT_CONFIGS)
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="",
                    help=f"comma-separated config names (default: all): {names}")
    ap.add_argument("--list-configs", action="store_true",
                    help="list named configs and exit")
    ap.add_argument("--coords", default=None,
                    help="semicolon-separated x,y,z chunks "
                         "(default: curated LNH coverage set)")
    ap.add_argument("--seed", type=int, default=20260214)
    ap.add_argument("--solidity", type=float, default=0.30)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--lnh-chunks", type=int, default=2000)
    ap.add_argument("--kernel-dir", default=str(ROOT / "kernel"))
    ap.add_argument("--device", default=os.environ.get("GPC_DEVICE"))
    ap.add_argument("--no-build", action="store_true",
                    help="do not rebuild the kernel image before loading")
    ap.add_argument("--label", default=None,
                    help="label stored in JSON, e.g. gpc or emu")
    ap.add_argument("--out", help="write snapshot as JSON to this file")
    ap.add_argument("--json", action="store_true",
                    help="print snapshot as JSON instead of a summary")
    ap.add_argument("--baseline", metavar="FILE",
                    help="compare generated snapshot against a baseline JSON "
                         "file ('-' = stdin)")
    ap.add_argument("--compare-only", nargs=2, metavar=("BASELINE", "CURRENT"),
                    help="compare two existing JSON snapshots and exit")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_configs:
        for name, spec in DEFAULT_CONFIGS.items():
            print(f"{name:22s} {spec}")
        return 0
    if args.compare_only:
        base = load_results(args.compare_only[0])
        cur = load_results(args.compare_only[1])
        return compare_snapshots(base, cur)

    if args.configs:
        wanted = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in DEFAULT_CONFIGS]
        if unknown:
            raise SystemExit(f"unknown config(s): {', '.join(unknown)}; "
                             f"available: {', '.join(DEFAULT_CONFIGS)}")
    else:
        wanted = list(DEFAULT_CONFIGS)
    coords = parse_coords(args.coords)

    from wfc3d.profiles import profile_for
    needed = sorted({profile_for(DEFAULT_CONFIGS[name]["mode"],
                                 DEFAULT_CONFIGS[name]["field"])
                     for name in wanted})
    missing_images = [
        Path(args.kernel_dir) / "sw-kernel" / f"sw_kernel_{profile}.rawbinary"
        for profile in needed
        if not (Path(args.kernel_dir) / "sw-kernel" /
                f"sw_kernel_{profile}.rawbinary").is_file()
    ]
    if missing_images:
        raise SystemExit(
            "kernel image(s) not found:\n  " +
            "\n  ".join(str(p) for p in missing_images) +
            "\nBuild them on a machine with the RISC-V toolchain "
            "(make -C kernel) or copy them next to the sources.")

    results: dict[str, dict] = {}
    for name in wanted:
        spec = DEFAULT_CONFIGS[name]
        _log(f"[{name}] {len(coords)} chunk(s) ...")
        res = run_config(name, spec, args, coords)
        results[name] = res
        nonzero = sum(int(c["nonzero"] > 0) for c in res["chunks"].values())
        _log(f"[{name}] {nonzero}/{len(coords)} non-empty chunk(s)")

    snapshot = {
        "version": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label": args.label,
        "seed": args.seed,
        "solidity": args.solidity,
        "attempts": args.attempts,
        "coords": [list(c) for c in coords],
        "configs": results,
    }
    if args.out:
        Path(args.out).write_text(
            json.dumps(snapshot, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    if args.json:
        print(json.dumps(snapshot, indent=2, sort_keys=True))
    else:
        print(f"{'config':22s} {'chunks':>6s} {'non-empty':>9s}")
        for name, res in results.items():
            chunks = res["chunks"].values()
            nonzero = sum(int(c["nonzero"] > 0) for c in chunks)
            print(f"{name:22s} {len(res['chunks']):6d} {nonzero:9d}")

    rc = 0
    if args.baseline:
        baseline = load_results(args.baseline)
        print()
        rc = compare_snapshots(baseline, snapshot)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
