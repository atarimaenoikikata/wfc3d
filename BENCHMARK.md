# World-server generator benchmark: real GPC vs gpc-emu

Date: 2026-12-27  
Commit: `d384459` (both local workspace and `teracloud1:~/wfc3d`; no source changes)  
Benchmark script: `scripts/bench_generators.py` (direct `GpcGenerator`, no world-server/SQLite/disk store)

## Environment

- **Both runs**: `ssh teracloud1`, project `~/wfc3d` at `d384459`.
  Host: x86_64 Linux 7.0.0-44-generic, Intel Xeon Gold 6230R @ 2.10 GHz (104 logical CPUs).
- **Real GPC**: device access through `gpc64io` (`GPC_DEVICE_MINORS=2` in the server environment;
  no `/dev/gpc0` node on this host). Live world-server was stopped for this run and restarted
  afterwards (see below).
- **gpc-emu**: run on `teracloud1` on the same host, using the gpc-emu drop-in shim at
  `/home/jovyan/wfc3d/gpc-emu/target/release/liblnh64.so`
  (with `lnh64.so -> liblnh64.so`, `libgpc_emu.so`).
  The shim is in-process and does not open `/dev/gpc*`, so it coexisted with the live
  real-GPC world-server (which was not stopped for the emu run); only one emulator
  process ran at a time.
- **Kernel images**: built on `teracloud1` from `d384459`; benchmark uses the
  `primitives` and `pruned` profiles:
  - `sw_kernel_primitives.rawbinary`: `be6a708e72fd6e9239cdcb449a405aa3c47023bbac9cedfa36c534ff85f5b468`
  - `sw_kernel_pruned.rawbinary`: `fe046b3e7336e25b0e4dd8071a91f89287ec0553bed2fd21e9dbbc69e28f3403`
  - Local workspace images were verified byte-identical (same SHA-256) to the `teracloud1` images.

## Methodology

Configurations: all 4 `primitives` CSG presets (`garden`, `spires`, `caverns`, `crystals`)
and all 4 `pruned` presets (`lattice`, `roots`, `coral`, `ruins`).
All use tileset preset `grove`, field `plateaus`, with `canopy=True` where applicable.

Common parameters:

- `--chunks 8` deterministic chunk coordinates around `(0,0,0)` (nearest first)
- `--repeat 3` fresh generator per repeat => 24 timed chunks per configuration
- `--seed 20260214`, `--solidity 0.30`, `--attempts 4`, `--lnh-chunks 2000`
- `--no-build` (existing kernel images from commit `d384459`)
- Timed region: `generator.generate(coord)` only; kernel/tileset setup is reported separately.
  Each `payload` is the returned chunk payload (4096 bytes for every configuration).

Exact commands:

```bash
# Real GPC (server stopped first, restarted afterwards)
ssh teracloud1 'cd ~/wfc3d && ./world-server/world-server-service stop && \
  python3 scripts/bench_generators.py --no-build --label gpc \
    --chunks 8 --repeat 3 --seed 20260214 \
    --configs primitives-garden,primitives-spires,primitives-caverns,primitives-crystals,pruned-lattice,pruned-roots,pruned-coral,pruned-ruins \
    --out /tmp/gpc_bench.json'

# gpc-emu on teracloud1 (server left running)
ssh teracloud1 'cd ~/wfc3d && \
  LD_LIBRARY_PATH=$PWD/gpc-emu/target/release python3 scripts/bench_generators.py \
    --no-build --label emu \
    --chunks 8 --repeat 3 --seed 20260214 \
    --configs primitives-garden,primitives-spires,primitives-caverns,primitives-crystals,pruned-lattice,pruned-roots,pruned-coral,pruned-ruins \
    --out /tmp/emu_bench.json'

# Comparison
python3 scripts/bench_generators.py --compare-only /tmp/emu_bench.json /tmp/gpc_bench.json
```

## Results

Per-chunk timings are in milliseconds. Speedup = emu mean / real-GPC mean.
`setup total` is the sum of generator setup time over the 3 repeats
(real GPC ≈ 248–254 ms per generator; emu ≈ 170–212 ms per generator).

### Primitives (`mode=primitives`)

| Config | GPC mean | GPC median | GPC min/max | emu mean | emu median | emu min/max | Speedup | Setup total GPC / emu (ms) | Payload (bytes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primitives-garden   | 18.1 | 21.6 | 2.5 / 29.8  | 50.4 | 59.9 | 4.2 / 87.5  | 2.79x | 763.1 / 568.0 | 4096 |
| primitives-spires   | 30.9 | 34.2 | 9.0 / 38.8  | 79.5 | 85.0 | 34.7 / 132.0 | 2.58x | 744.8 / 577.4 | 4096 |
| primitives-caverns  | 45.6 | 50.6 | 6.4 / 65.7  | 96.0 | 102.8 | 23.8 / 128.0 | 2.11x | 744.2 / 573.4 | 4096 |
| primitives-crystals | 27.5 | 28.5 | 6.9 / 37.5  | 77.3 | 78.5 | 25.3 / 120.3 | 2.80x | 757.2 / 582.1 | 4096 |

### Pruned (`mode=pruned`)

| Config | GPC mean | GPC median | GPC min/max | emu mean | emu median | emu min/max | Speedup | Setup total GPC / emu (ms) | Payload (bytes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pruned-lattice | 43.1 | 53.8 | 3.2 / 65.3 | 121.2 | 153.1 | 4.8 / 204.3 | 2.81x | 747.6 / 569.4 | 4096 |
| pruned-roots   | 41.4 | 51.4 | 3.0 / 69.4 | 115.7 | 140.8 | 4.7 / 180.1 | 2.80x | 743.4 / 509.9 | 4096 |
| pruned-coral   | 38.7 | 47.9 | 3.0 / 59.6 | 111.3 | 134.2 | 4.7 / 231.1 | 2.87x | 754.4 / 636.4 | 4096 |
| pruned-ruins   | 45.9 | 61.2 | 3.0 / 66.7 | 126.9 | 164.8 | 4.6 / 287.0 | 2.76x | 744.9 / 527.8 | 4096 |

All 24 samples per configuration were non-empty and returned 4096-byte payloads.

## Summary observations

- **Fastest preset**: `primitives-garden` on both real GPC (18.1 ms mean, 21.6 ms median)
  and gpc-emu (50.4 ms mean, 59.9 ms median).
- **Slowest preset**: `pruned-ruins` on both real GPC (45.9 ms mean, 61.2 ms median)
  and gpc-emu (126.9 ms mean, 164.8 ms median). Among primitives, `primitives-caverns`
  is slowest (45.6 ms GPC, 96.0 ms emu).
- **Pruned vs primitives**: all four pruned presets are 38.7–45.9 ms/chunk mean on GPC
  and 111.3–126.9 ms/chunk on emu, roughly 2.1–2.5x the cost of `primitives-garden`
  on both backends and comparable to `primitives-caverns`. This gap includes both BFS
  pruning and the different CSG geometry presets, so it is not a pure pruning-only
  overhead measurement.
- **GPC vs emu**: real GPC is faster in every configuration, 2.11x–2.87x on means,
  with a geometric-mean speedup of **2.68x** over all 8 configs.
- **Variance**: per-chunk min values are much lower than medians (e.g. ~3 ms GPC / ~4.2–4.8 ms emu
  for low-work chunks), so medians exceed means for several configs, especially pruned
  presets. Max per-chunk times are 29.8–69.4 ms on GPC and 87.5–287.0 ms on emu.
- **Setup**: real-GPC generator setup totals ~744–763 ms for 3 fresh generators
  (~248–254 ms each), versus ~510–636 ms on emu (~170–212 ms each).
  Setup is excluded from per-chunk timing.
- **Payload**: constant 4096 bytes across all presets/modes.
