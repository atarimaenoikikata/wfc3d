#!/usr/bin/env python3
"""Benchmark the world-server chunk generators across configurations.

Runs ``GpcGenerator`` directly: no world-server, no SQLite store and no
per-chunk disk writes.  Only the generation itself is timed (the time spent
inside ``generator.generate(coords)``, including LNH payload extraction for
layer modes); kernel/tileset setup is reported separately.

Examples:
    # On a machine with a real GPC (builds the kernel unless --no-build):
    python3 scripts/bench_generators.py --out /tmp/gpc.json

    # Locally through the gpc-emu shim:
    scripts/bench_generators_emu.sh --out /tmp/emu.json

    # Run on the GPC and print speedups against an emu JSON (may be piped):
    python3 scripts/bench_generators.py --no-build --baseline /tmp/emu.json

    # Compare two saved JSON files without touching a GPC:
    python3 scripts/bench_generators.py --compare-only /tmp/emu.json /tmp/gpc.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "world-server")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Named configurations mirroring world-server worlds.  ``csg_preset`` only
# affects primitives/pruned modes; the preset/field are still passed through
# because GpcGenerator always uploads a tileset.
DEFAULT_CONFIGS = {
    "wfc-caves": {
        "preset": "caves", "field": "caverns", "mode": "wfc",
    },
    "wfc-grove-canopy": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "wfc",
    },
    "hybrid-grove": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "hybrid",
    },
    "primitives-garden": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "primitives",
        "csg_preset": "garden",
    },
    "primitives-spires": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "primitives",
        "csg_preset": "spires",
    },
    "primitives-caverns": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "primitives",
        "csg_preset": "caverns",
    },
    "primitives-crystals": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "primitives",
        "csg_preset": "crystals",
    },
    "pruned-lattice": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "pruned",
        "csg_preset": "lattice",
    },
    "pruned-roots": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "pruned",
        "csg_preset": "roots",
    },
    "pruned-coral": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "pruned",
        "csg_preset": "coral",
    },
    "pruned-ruins": {
        "preset": "grove", "field": "plateaus", "canopy": True,
        "mode": "pruned",
        "csg_preset": "ruins",
    },
}


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _benchmark_coords(count: int) -> list[tuple[int, int, int]]:
    """Deterministic chunk coordinates around the origin (nearest first)."""
    from wfc3d.world import chunks_around

    if count < 1:
        raise ValueError("chunks must be >= 1")
    radius = 0
    while True:
        coords = chunks_around((0, 0, 0), radius)
        if len(coords) >= count:
            return coords[:count]
        radius += 1


def run_config(name: str, spec: dict, args) -> dict:
    from wfc3d.tileset import get as get_tileset
    from world_server.generator import GpcGenerator

    coords = _benchmark_coords(args.chunks)
    samples_ms: list[float] = []
    payload_sizes: set[int] = set()
    setup_ms_total = 0.0

    for rep in range(args.repeat):
        tileset = get_tileset(spec["preset"])
        t0 = time.perf_counter()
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
        setup_ms_total += (time.perf_counter() - t0) * 1e3
        try:
            for coord in coords:
                t0 = time.perf_counter()
                payload, _meta = generator.generate(coord)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if not payload:
                    raise RuntimeError(
                        f"{name}: empty payload for chunk {coord}")
                payload_sizes.add(len(payload))
                samples_ms.append(dt_ms)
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
        "chunks": len(coords),
        "repeat": args.repeat,
        "payload_bytes": sorted(payload_sizes),
        "setup_ms_total": setup_ms_total,
        "samples_ms": samples_ms,
        "ms_per_chunk": statistics.mean(samples_ms),
        "median_ms_per_chunk": statistics.median(samples_ms),
        "min_ms_per_chunk": min(samples_ms),
        "max_ms_per_chunk": max(samples_ms),
        "total_ms": sum(samples_ms),
    }


def load_results(path: str) -> dict:
    if path == "-":
        return json.load(sys.stdin)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def print_comparison(baseline: dict, current: dict) -> None:
    base_label = baseline.get("label") or "baseline"
    cur_label = current.get("label") or "current"
    print(f"baseline: {base_label} (chunks={baseline.get('chunks')}, "
          f"repeat={baseline.get('repeat')})")
    print(f"current:  {cur_label} (chunks={current.get('chunks')}, "
          f"repeat={current.get('repeat')})")
    print()
    print(f"{'config':22s} {'baseline ms/chunk':>19s} "
          f"{'current ms/chunk':>18s} {'speedup':>10s}")
    base_results = baseline.get("results", {})
    cur_results = current.get("results", {})
    speedups: list[float] = []
    for name in cur_results:
        if name not in base_results:
            continue
        b = float(base_results[name]["ms_per_chunk"])
        c = float(cur_results[name]["ms_per_chunk"])
        if c <= 0:
            continue
        speedup = b / c
        speedups.append(speedup)
        print(f"{name:22s} {b:19.1f} {c:18.1f} {speedup:9.2f}x")
    if speedups:
        geo = statistics.geometric_mean(speedups)
        print()
        print(f"{cur_label} is {geo:.2f}x faster than {base_label} "
              f"(geometric mean over {len(speedups)} configs)")


def parse_args(argv=None):
    names = ", ".join(DEFAULT_CONFIGS)
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="",
                    help=f"comma-separated config names (default: all): {names}")
    ap.add_argument("--list-configs", action="store_true",
                    help="list named configs and exit")
    ap.add_argument("--chunks", type=int, default=4,
                    help="chunks to generate per config (default: 4)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="repeat the chunk set with a fresh generator (default: 1)")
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
    ap.add_argument("--out", help="write results as JSON to this file")
    ap.add_argument("--json", action="store_true",
                    help="print results as JSON instead of a table")
    ap.add_argument("--baseline", metavar="FILE",
                    help="compare against a baseline JSON file ('-' = stdin)")
    ap.add_argument("--compare-only", nargs=2, metavar=("BASELINE", "CURRENT"),
                    help="compare two existing JSON files and exit")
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
        print_comparison(base, cur)
        return 0

    if args.configs:
        wanted = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in DEFAULT_CONFIGS]
        if unknown:
            raise SystemExit(f"unknown config(s): {', '.join(unknown)}; "
                             f"available: {', '.join(DEFAULT_CONFIGS)}")
    else:
        wanted = list(DEFAULT_CONFIGS)
    if args.chunks < 1:
        raise SystemExit("--chunks must be >= 1")
    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")

    from wfc3d.profiles import profile_for
    needed = sorted({profile_for(DEFAULT_CONFIGS[name]["mode"],
                                 DEFAULT_CONFIGS[name]["field"],
                                 canopy=bool(DEFAULT_CONFIGS[name].get("canopy", False)))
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
        _log(f"[{name}] chunks={args.chunks} repeat={args.repeat} ...")
        res = run_config(name, spec, args)
        results[name] = res
        _log(f"[{name}] {res['ms_per_chunk']:.1f} ms/chunk "
             f"(median {res['median_ms_per_chunk']:.1f}, "
             f"setup {res['setup_ms_total']:.0f} ms)")

    payload = {
        "version": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label": args.label,
        "chunks": args.chunks,
        "repeat": args.repeat,
        "seed": args.seed,
        "solidity": args.solidity,
        "attempts": args.attempts,
        "results": results,
    }
    if args.out:
        Path(args.out).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"{'config':22s} {'ms/chunk':>10s} {'median':>10s} "
              f"{'min':>10s} {'max':>10s}")
        for name, res in results.items():
            print(f"{name:22s} {res['ms_per_chunk']:10.1f} "
                  f"{res['median_ms_per_chunk']:10.1f} "
                  f"{res['min_ms_per_chunk']:10.1f} "
                  f"{res['max_ms_per_chunk']:10.1f}")

    if args.baseline:
        baseline = load_results(args.baseline)
        print()
        print_comparison(baseline, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
