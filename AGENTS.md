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
  sw-kernel/src/sw_kernel_main.cpp  handlers: ping, init_tileset, generate_chunk,
                                    get_chunk, delete_chunk, world_stats,
                                    bench_lnh, seam_domains
  sw-kernel/src/wfc.hxx            WFC solver (domains, sockets, MRV, seams)
  sw-kernel-lib/                   vendored LNH/MQ/chains library
  include/gpc_handlers.h           handler ids = line numbers (cpp-preprocessed)
  include/common_struct.h          wire structs (documentation)
wfc3d/                      Python package
  gpc.py                    build/load kernel, ctypes gpc64io wrapper, handlers
  tileset.py                Tile/Tileset, sockets, compat masks, density priors
  samples.py                periodic voxel samples -> tilesets (5 presets)
  density.py                target fill-fraction fields (5 fields)
  reference.py              bit-exact NumPy mirror of the kernel + validators
  world.py                  chunk store, deterministic seeds, LRU eviction
  render.py                 anywidget viewer + standalone HTML export
  plot.py                   server-side ray-cast previews / slices (NumPy)
  static/viewer.js          WebGL2 voxel renderer (mesher + fly camera)
notebook/wfc3d.py           jupytext percent source -> wfc3d.ipynb
notebook/wfc3d.ipynb        executed notebook with outputs
scripts/                    deploy.sh, checks, benchmarks, previews
results/                    generated images + results/world.html
local-notes/                historical agent notes (PLAN/PROGRESS/ORIGINAL_PROMPT)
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
  `cpp` on it. Adding handlers shifts later ids (fine; keep header valid).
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
  Remote device is typically `/dev/gpc0` (or `GPC_DEVICE`).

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
- Local workspace `/w/teracloud` has **no GPC**.
- Remote GPC machine: **`ssh teracloud1`** (plain ssh). Remote project dir: `~/wfc3d`.
  Remote machine doesn't have general internet (firewalled), but has access to some repos like pip.
- `scripts/deploy.sh` tars the repo to the remote over `ssh` (host defaults to
  `teracloud1`, override with `WFC_REMOTE_HOST`; remote dir override with
  `WFC_REMOTE_DIR`). Excludes `.git`, caches, build artifacts.
- Remote has: `riscv64-unknown-elf-g++`, `make`, Python 3 + NumPy,
  `gpc64io`, `jupytext`, `jupyter`/`nbconvert`, `anywidget`, `node`.
  (If it doesn't, install.)
- Local (no GPC) can run: `scripts/preview.py` (ASCII/fields, reference WFC),
  reference-based exploration, and node headless tests if node is installed.
  Anything using `Kernel` (check_kernel, check_world, bench_lnh,
  check_widget_stream) needs the GPC machine.
- GPC documentation: read the converted Markdown in
  `./gpc-doc/markdown/` (entry point: `gpc-doc/markdown/hackathon2026/index.md`;
  docs section: `gpc-doc/markdown/hackathon2026/docs/index.md`). The scraped
  source HTML/assets are in `./gpc-doc/raw/`. The local dump is complete; no
  live docs server is needed.
- `local-notes/` is historical context (original prompt, plan, progress).
- `local-notes/` and `gpc-doc/` are gitignored.

## Build, test, run
```bash
# Deploy to the GPC machine (use ssh teracloud1; no rsync there)
./scripts/deploy.sh

# Build kernel and run end-to-end check on the GPC machine
ssh teracloud1 'cd ~/wfc3d && make -C kernel'
ssh teracloud1 'cd ~/wfc3d && python3 scripts/check_kernel.py caves uniform 1 7'

# Other GPC checks / benchmarks
ssh teracloud1 'cd ~/wfc3d && python3 scripts/check_world.py caves 1 7'
ssh teracloud1 'cd ~/wfc3d && python3 scripts/bench_lnh.py'
ssh teracloud1 'cd ~/wfc3d && python3 scripts/check_widget_stream.py'

# Headless viewer/widget/export/wire tests (node + anywidget)
ssh teracloud1 'cd ~/wfc3d && node scripts/check_viewer.js'
ssh teracloud1 'cd ~/wfc3d && node scripts/check_widget.js'
ssh teracloud1 'cd ~/wfc3d && python3 scripts/dump_widget_state.py > /tmp/w.json &&
                node scripts/check_wire.js /tmp/w.json'
ssh teracloud1 'cd ~/wfc3d && node scripts/check_export.js results/world.html'

# Regenerate and execute the notebook on the GPC machine
ssh teracloud1 'cd ~/wfc3d && jupytext --to ipynb notebook/wfc3d.py -o notebook/wfc3d.ipynb'
ssh teracloud1 'cd ~/wfc3d && jupyter nbconvert --to notebook --execute --inplace notebook/wfc3d.ipynb'
```
Library API:
```python
from wfc3d.gpc import Kernel
from wfc3d.tileset import get
from wfc3d.world import World, chunks_around
k = Kernel("kernel"); k.build(); k.load()
ts = get("caves")                 # caves | islands | terrain | spires | arches
k.init_tileset(ts)
w = World(k, ts, seed=42, field="caverns", field_args={"solidity": 0.3})
w.generate_region(chunks_around((0, 0, 0), 1))
k.close()
```
Fields: `uniform`, `terrain`, `caverns`, `islands`, `spires`. Chunk generation
on one GPC is ~0.25–0.30 s (16^3 voxels), ~1.1k LNH lookups and ~24k
propagation steps per chunk; kernel RAM ~26 KB / 64 KB.

## Conventions
- Python 3, NumPy; keep modules importable without anywidget/GPC where possible
  (render.py handles missing anywidget; reference/plot/density are CPU-only).
- Keep the viewer self-contained: inline JS, no CDN (workspace is offline).
- Keep kernel and reference bit-exact; validate with `scripts/check_kernel.py`
  (0 adjacency violations, GPC == NumPy) after kernel/tileset changes.
- Keep `notebook/wfc3d.py` as jupytext source; regenerate `.ipynb` and results
  via nbconvert on the GPC machine.
- Preserve Russian user-facing text in the notebook/README; code comments/docs
  are mostly English.
- Do not commit `local-notes/` or `gpc-doc/`.
