# wfc3d (infinite 3D voxel WFC on the GPC)

## Project
Procedural generation of infinite 3D voxel worlds (caves, floating islands,
terrain, spires, arches) with **Wave Function Collapse**, running the expensive
constraint propagation on the **GPC** (TeraCloud / «Леонард Эйлер», RISC-V
software kernel + LNH/MQ hardware) and rendering client-side in WebGL2 inside a
Jupyter notebook. Generation is parameterised: tileset preset, density field,
world seed, view/region.

Goal state: a polished notebook + reusable Python package + GPC kernel, with
exact chunk seams (currently limited by the 64-tile domain), robust streaming,
and clean tests. The project works end-to-end but is **not finished**; bugs and
known limitations remain (see below).

## Repository layout
```
kernel/                     GPC software kernel (riscv64 C++)
  sw-kernel/src/sw_kernel_main.cpp  core handlers + conditional module dispatch
  sw-kernel/src/wfc.hxx            WFC solver (domains, sockets, MRV, seams)
  sw-kernel/src/canopy.hxx         deterministic canopy mask generator
  sw-kernel/src/layers.hxx         LNH layers, hardware CSG, chunk extraction
  sw-kernel/src/emit_wfc.hxx       WFC chunk -> LNH BASE layer
  sw-kernel/src/emit_canopy.hxx    canopy mask -> LNH DETAIL layer
  sw-kernel/src/primitives.hxx     integer CSG geometry presets
  sw-kernel/src/prune.hxx          LNH BFS reachability pruning
  sw-kernel/Makefile               builds one image per PROFILE (wfc, hybrid, ...)
  sw-kernel-lib/                   vendored LNH/MQ/chains library
  include/gpc_handlers.h           handler ids = line numbers (cpp-preprocessed)
  include/module_defs.h            kernel ABI version + module bitmask
  include/common_struct.h          wire structs (documentation)
wfc3d/                      Python package
  gpc.py                    build/load kernel profile, ctypes gpc64io wrapper
  profiles.py               kernel profile -> module sets and profile_for(mode, field, canopy)
  tileset.py                Tile/Tileset, sockets, compat masks, density priors
  samples.py                periodic voxel samples -> tilesets (6 presets incl. grove)
  density.py                target fill-fraction fields (6 fields incl. plateaus)
  reference.py              bit-exact NumPy mirror of the kernel + validators
  world.py                  chunk store, deterministic seeds, LRU eviction
  render.py                 anywidget viewer + standalone HTML export
  plot.py                   server-side ray-cast previews / slices (NumPy)
  static/viewer.js          WebGL2 voxel renderer (mesher + fly camera)
notebook/wfc3d.py           jupytext percent source -> wfc3d.ipynb
notebook/wfc3d.ipynb        executed notebook with outputs
scripts/                    deploy.sh, checks (incl. check_profiles.py), benchmarks
                            (incl. bench_generators.py + bench_generators_emu.sh,
                            check_emu_parity.py + check_emu_parity_emu.sh), previews
results/                    generated images + results/world.html
local-notes/                historical agent notes + local env instructions (gitignored)
gpc-doc/                    GPC documentation dump (gitignored)
  raw/                      scraped HTML + assets from the site
  markdown/                 converted Markdown (preferred for reading)
```

## Data model and algorithm
- WFC cell = 2x2x2 voxel tile; chunk = 8x8x8 cells = 16x16x16 voxels.
- Tile = 8-bit occupancy + 8 material ids. Face socket = 4-bit occupancy of
  that 2x2 face. Tiles are face-compatible iff sockets match (overlapping WFC).
- Domain = 64-bit mask of possible tiles (one bit = collapsed). `MAX_TILES=64`.
- LNH structure 1 stores `(cx,cy,cz,idx) -> domain`; key =
  `cx<<44 | cy<<28 | cz<<12 | idx` (coords biased by 32768,
  `idx = x<<6 | y<<3 | z`), value = domain mask. A chunk is one key range.
- `generate_chunk` flow: fill domains -> constrain boundary cells from stored
  neighbours -> level-synchronous propagation (512-bit dirty bitmap) -> MRV
  collapse with random tie-break, weighted by density-bucket prior -> on
  contradiction retry with derived seed -> store 512 domains via
  `lnh_ins_async` + `lnh_sync` -> send 512 tile ids.
- Tolerance ladder so chunks never fail: per-cell minimal tolerance (`-1`),
  then global tol 2, then tol 4 (ignore neighbour).
- Chunk seed = blake2b(world_seed, cx, cy, cz) -> order-independent determinism.
- Kernel has no FPU: prior table (bucket -> per-tile weight, 16 buckets) is
  computed on the host and uploaded once.
- Direction order everywhere: `PX,NX,PY,NY,PZ,NZ`.

## Wire protocol / kernel facts (important when editing)
- Handler ids are `__LINE__` in `include/gpc_handlers.h`; `def_handlers()` runs
  `cpp` on it. Adding handlers shifts later ids (fine; keep header valid);
  append new handlers at the end to keep existing ids stable.
- The kernel is built as separate images per profile (`sw_kernel_<profile>.rawbinary`,
  see `wfc3d/profiles.py` and `kernel/sw-kernel/Makefile`). `Kernel.load(profile)`
  validates the image's module bitmask via `kernel_info`. World-server reloads
  the image only when the mode/field profile changes; `sw_kernel.rawbinary` is
  the `full` compatibility alias.
- Requests: `[MAGIC=0x57464333, ...]`. `generate_chunk` header is 6 words
  (magic, cx, cy, cz, seed, attempts) + **32 words** of packed 4-bit densities
  (`NDW = NC/16`), replies 5 words + 64 words of packed tile ids.
  `init_tileset` payload is ~1796 words sent in one `mq_send_buf`.
- Sockets are sent tile-major (6 per tile) and read tile-major in the kernel.
- MQ buffers passed to `mq_send_buf`/`mq_receive_buf` are async: keep the
  Python buffer alive until `join()` (gpc.py stores `_tx_buf`/`_rx_buf`).
- `mq_send` flushes at handler end; use `mq_send_flush` for progress markers.
- Program RAM 64 KB, stack 8 KB: no large static buffers; read long payloads
  directly from the MQ. MQ ring in MSG memory is small (252 words), but a single
  ~1.8k-word `mq_send_buf` works because the kernel consumes while sending.
- LNH: 8 structures (1..7 usable), ~100 significant key bits, 64-bit values.
- **Any change to `wfc.hxx` must be mirrored bit-exactly in `wfc3d/reference.py`**
  (same RNG, MRV order, propagation, priors, retry ladder); the kernel check
  compares them bit-for-bit.
- GPC is a singleton per workspace: `graphdb-service stop` frees it; a running
  Jupyter kernel that loaded the kernel also owns the device. Shut down notebook
  kernels before running CLI checks; the widget is fine inside its own kernel.
  GPC device is typically `/dev/gpc0` (or `GPC_DEVICE`).

## Current status, limitations and TODO
- Working: kernel, Python package, bit-exact reference, notebook with widget +
  HTML export, headless JS/Python test suites.
- Seam mismatch is **structural**, not a bug: a 64-tile domain cannot be
  triple-closed (chunk corners need >=128 patterns), so ~5% of boundary voxels
  differ across independently solved chunks. Future: 128-tile domain (2 words
  per domain) + triple-closed ~242-pattern tileset gives exact seams (measured
  offline: 0 mismatches, 0 failures).
- Verify `delete_chunk` actually trims LNH on eviction.
- Viewer currently uses per-face quads; optional greedy mesher.
- Other bugs still to be ironed out; don't assume existing behaviour is final.

## Development environment
- GPC documentation: read the converted Markdown in
  `./gpc-doc/markdown/` (entry point: `gpc-doc/markdown/hackathon2026/index.md`;
  docs section: `gpc-doc/markdown/hackathon2026/docs/index.md`). The scraped
  source HTML/assets are in `./gpc-doc/raw/`. The local dump is complete; no
  live docs server is needed.
- `local-notes/` is historical context (original prompt, plan, progress) and
  local environment instructions. See `local-notes/AGENTS.md` for
  environment-specific setup (remote GPC host, deploy, remote commands).
- `local-notes/` and `gpc-doc/` are gitignored.

## Build, test, run
Run from the project root on a machine with GPC (see `local-notes/AGENTS.md`
for this environment's remote setup):
```bash
# Build kernel and run end-to-end check
make -C kernel                 # builds all profiles + sw_kernel.rawbinary alias
python3 scripts/check_kernel.py caves uniform 1 7
python3 scripts/check_profiles.py

# Other GPC checks / benchmarks
python3 scripts/check_world.py caves 1 7
python3 scripts/bench_lnh.py
python3 scripts/check_widget_stream.py

# Benchmark world-server generators; emu wrapper runs locally without GPC
scripts/bench_generators_emu.sh --out /tmp/emu.json
python3 scripts/bench_generators.py --no-build --baseline /tmp/emu.json

# LNH worldgen parity between real GPC and gpc-emu (payload + layer hashes)
scripts/check_emu_parity_emu.sh --out /tmp/emu.json
python3 scripts/check_emu_parity.py --no-build --out /tmp/gpc.json
python3 scripts/check_emu_parity.py --compare-only /tmp/emu.json /tmp/gpc.json

# Headless viewer/widget/export/wire tests (node + anywidget)
node scripts/check_viewer.js
node scripts/check_widget.js
python3 scripts/dump_widget_state.py > /tmp/w.json &&
                node scripts/check_wire.js /tmp/w.json
node scripts/check_export.js results/world.html

# Regenerate and execute the notebook
jupytext --to ipynb notebook/wfc3d.py -o notebook/wfc3d.ipynb
jupyter nbconvert --to notebook --execute --inplace notebook/wfc3d.ipynb
```
Library API:
```python
from wfc3d.gpc import Kernel
from wfc3d.tileset import get
from wfc3d.world import World, chunks_around
k = Kernel("kernel"); k.build(); k.load()
ts = get("caves")                 # caves | islands | terrain | spires | arches | grove
k.init_tileset(ts)
w = World(k, ts, seed=42, field="caverns", field_args={"solidity": 0.3})
w.generate_region(chunks_around((0, 0, 0), 1))
k.close()
```
Fields: `uniform`, `terrain`, `caverns`, `islands`, `spires`, `plateaus`.
Canopy overlay is an independent option (`use_canopy` / world-server `canopy`
checkbox, `--canopy`) for all `chunks` modes, not a field. Chunk generation
on one GPC is ~0.25–0.30 s (16^3 voxels), ~1.1k LNH lookups and ~24k
propagation steps per chunk; kernel RAM ~26 KB / 64 KB.

## Conventions
- Python 3, NumPy; keep modules importable without anywidget/GPC where possible
  (render.py handles missing anywidget; reference/plot/density are CPU-only).
- Keep the viewer self-contained: inline JS, no CDN (must work offline).
- Do not use CSS blur effects (`filter: blur`, `backdrop-filter`): they can
  cause lag over the WebGL canvas.
- Keep kernel and reference bit-exact; validate with `scripts/check_kernel.py`
  (0 adjacency violations, GPC == NumPy) after kernel/tileset changes.
- Keep `notebook/wfc3d.py` as jupytext source; regenerate `.ipynb` and results
  via nbconvert on a machine with GPC.
- Preserve Russian user-facing text in the notebook/README; code comments/docs
  are mostly English.
- Deploy through `git push`. If the files are not committed yet, commit them to a temporary branch, push that, and check out on the remote.
  Do not use `tar ... | ssh` unless you're transferring temporary files that are not to be committed.
- Do not commit `local-notes/` or `gpc-doc/`.
