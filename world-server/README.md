# world-server

Standalone multi-user web server for the **wfc3d** voxel world, built around
the GPC's LNH structures.  One server process owns the GPC and one world at a
time; users log in with a shared password and each gets an independent WebGL2
view (the existing `wfc3d/static/viewer.js`) with their own camera.  A separate
admin password unlocks world reset, world settings and server shutdown.  No
notebook or Jupyter is needed.

The server is centred on sparse LNH layers (structures 2–7): generation,
hardware CSG composition (`AND`/`OR`/`NOT` over key sets), chunk extraction and
BFS reachability pruning all run on the GPC.  The default world is an
ephemeral `primitives`/`spires` world with the `grove` preset; WFC remains
available as the compatibility baseline generator and as a source that can be
materialised into LNH layers.

```
browser (viewer.js + static/app.js + static/main.js)
   │  HTTP + WebSocket; first WS message = {"type":"auth","password":...}
   ▼
world-server (aiohttp)
   ├─ sessions / per-user camera, view subscriptions, round-robin scheduler
   ├─ RAM payload cache + SQLite canonical chunk store
   └─ one GPC worker thread (World or LayeredWorld; LNH layers, CSG and BFS)
```

## Formats and generation modes

`--format` (or the admin panel **Format** selector, the first control in
**World gen settings**) chooses the chunk-source format:

- `chunks` (default) — per-chunk WFC / LNH-layer chunk sources.  `--mode`
  selects one of `wfc`, `hybrid`, `primitives` or `pruned` (below).
- `morton` — Morton-keyed LNH worlds generated on the GPC.  `--mode` selects
  `fields`, `csg`, `graph`, `percolation`, `regions` or `hierarchical`; all
  produce final 4096-byte voxel payloads.  `fields`, `csg` and the
  graph-native modes `graph` (persistent feature-graph terrain, presets
  `chambers`/`bridges`), `percolation` (connected-component caves, presets
  `caverns`/`channels`) and `regions` (region-graph macro terrain, presets
  `hills`/`caverns`) ignore the WFC `field`, `canopy`, `biomes` and `attempts`
  settings (stored but hidden in the admin panel) and each has its own CSG
  preset list: `fields` uses `hills` (default) and `caverns`; `csg` uses
  `garden` (default) and `spires`; `graph`, `percolation` and `regions` use
  their first preset by default.  `hierarchical` uses two-level WFC: 4×4×4
  macro tiles first, then macro-constrained 2×2×2 fine tiles, with fine and
  macro domains stored in Morton-keyed LNH structure 1; `field`, `biomes`,
  `solidity`, `attempts` and the `preset`-selected macro tileset apply, while
  `canopy` and CSG presets do not.  Switching
  format or mode resets the world; the `fields`/`csg` identity records
  `format`, `preset`, `seed`, `field_args.solidity`, `mode`, `csg_preset` and
  `morton_version`; the graph-native modes record the same fields plus
  `graph_version` (1) instead of `morton_version`; the `hierarchical` identity
  records `format`, `preset`, `field`, `seed`, `field_args.solidity`,
  `attempts`, `mode` and `hier_version` (1) with no `csg_preset`, plus
  `"biomes": true` only when biomes are enabled.
- `wfc-tileset` — CPU-only floating WFC tileset gallery (no GPC or kernel
  needed).  It always shows both the preset's fine 2×2×2 tiles and the 4×4×4
  hierarchical macro tiles from
  `wfc3d.hierarchical.learn_for_preset(preset)` as two readable flat 8×8
  boards side-by-side in index order (row `i // 8` along Z, column `i % 8`
  along X), floating in empty air with one empty chunk column between them.
  `--mode` (`fine` default, or `macro`) is kept for world identity/statistics
  and selects which board's tile count is reported; it is hidden and omitted
  in the admin UI:
  - `fine`: pitch 4 voxels (2-voxel gap), tile `i` starts at
    `x = 1 + 4*col`, `z = 1 + 4*row`, `y = 6` (occupies `y=6..7`), spanning
    chunks `(cx,0,cz)` for `cx,cz` in `0..1` (2×2 chunks); tile materials use
    local `lx*4 + ly*2 + lz`.
  - empty separator: chunk column `cx = 2` is all zero.
  - `macro`: pitch 5 voxels (1-voxel gap), tile `i` starts at
    `x = 52 + 5*col`, `z = 4 + 5*row`, `y = 6` (occupies `y=6..9`), spanning
    chunks `(cx,0,cz)` for `cx` in `3..5` and `cz` in `0..2` (3×3 chunks);
    tile materials use local `lx*16 + ly*4 + lz`.

  Gallery chunk payloads are precomputed in 16³ uint8 material order
  `x*256 + y*16 + z`; every non-gallery chunk (including the separator column
  `cx = 2`) is an all-zero 4096-byte voxel payload.  `preset` selects the tileset; `field`, `seed`, `solidity`,
  `attempts`, `canopy`, `biomes` and `csg_preset` are irrelevant (stored but
  hidden in the admin panel and omitted from the browser settings payload).  The identity records
  `format: "wfc-tileset"`, `preset`, `mode` and `gallery_version` (1).

For the `chunks` format, `--mode` chooses how each chunk is built.  The
LNH-centric modes are listed first; `primitives` is the default:

- `primitives` (default) — the LNH-only ablation: **no WFC**; integer primitives are
  emitted on the GPC into LNH layers, composed by hardware CSG, and extracted
  back.  The optional canopy overlay can be enabled with `--canopy` / the
  admin **Canopy** checkbox (emitted into DETAIL).  The geometry comes from a
  separate **CSG preset**
  (`--csg-preset`, independent of the WFC `preset`): `garden` (seeded
  undulating ground, hash-placed rooted blobs, moss caps, tunnels/shafts and
  elaborate floating garden islands continuing infinitely upward in hashed
  48×48×48 sky macro-cells), `spires` (seeded rolling ground, hash-placed
  tapered leaning towers, hash-selected arches/rings/bridges, moss caps and
  elaborate floating ruin islands with tower/ring continuing infinitely upward
  in hashed 48×48×48 sky macro-cells), `caverns` (seeded strata continuing
  downward with no hard `-24` floor, a hashed 3D tunnel-node lattice with
  hash-selected connected tunnel segments, chambers and vertical shafts also
  continuing downward, pillars and debris; no upward floating islands), and
  `crystals` (seeded ground, hash-placed chalk crystal clusters with satellites,
  moss caps, floating shards and elaborate floating crystal clusters with rock
  bases and shards continuing infinitely upward in hashed 48×48×48 sky
  macro-cells).  The three upward-continuing sky presets (`garden`, `spires`,
  `crystals`) use all four LNH layers (`BASE`/`TOP`/`CARVE`/`DETAIL`) and the
  same LNH CSG composition (OR/NOT/OR); hardware AND composition and LNH BFS
  pruning are currently skipped for these floating structures (see `TODO.md`).
  All four presets are seeded, non-periodic, seam-consistent functions of
  `(seed, chunk)` and vary with `--seed`.  This is the mode that shows what LNH
  alone contributes.
- `pruned` — a separate generator with its own **CSG preset** set
  (`lattice`, `roots`, `coral`, `ruins`), independent of the `primitives`
  presets; the optional canopy overlay is also supported.  Each preset emits a dense seeded candidate scaffold/network (a
  space-frame lattice, rooted tendrils, branching chalk coral, or blocky ruin
  walls/columns) that is connected to the ground/spine by construction, then
  carves/erodes tunnels, pockets and one-voxel moats to sever selected interior
  pieces.  The LNH BFS reachability pass (`layer_prune`) then normalises FINAL
  in place, grows a frontier queue in SCRATCH from ground/support seeds (and
  chunk-boundary seeds when streaming one chunk at a time) using sparse key
  arithmetic, and deletes the severed unreachable islands while grounded/bridge
  structures survive.  A narrow erosion-protected trunk continues upward from
  the ground without a ceiling, with hashed preset-specific branches attached
  in every high-altitude chunk (all strictly chunk-local, so seams and streaming
  stay exact).  The stats panel shows BFS cycles and pruned voxel counts.
- `hybrid` — WFC (and the optional canopy overlay when `canopy` is enabled)
  is materialised into sparse LNH layers (struct 2–7) and composed by the
  kernel's hardware CSG (`layer_csg`); chunks are bit-identical to `wfc` for
  the same generation order and store the final 4096-byte voxel payload.
  Supports the optional `biomes` flag (see below).
- `wfc` — standard WFC on the GPC, with an optional Python canopy
  overlay controlled by the independent `canopy` generation flag (checkbox
  **Canopy** in the admin panel, `--canopy` on the CLI); canonical chunks
  store 512 tile ids.  This is the compatibility/baseline mode; its seam
  domains live in LNH structure 1.  Supports the optional `biomes` flag (see
  below).

`biomes` is an independent boolean generation toggle, default off, for
WFC-backed generators only: `chunks` `wfc`/`hybrid` and `morton`
`hierarchical`.  When enabled, a deterministic seed-dependent 3D biome map
(large warped value-noise regions, wavelength ~96 voxels, smooth transitions)
blends regional parameter variants of the selected density field (e.g.
`caverns` upper/lower/wide/narrow bands, `islands` high/low/dense/wispy,
`terrain` plains/hills/highlands, `spires` tall/short/broad, `plateaus`
flat/terraced/rugged/high, `uniform` dense/sparse).  The `mixed` field always
forces `biomes` on and switches between the terrain families (`caverns`,
`islands`, `terrain`, `spires`, `plateaus`) from region to region; its
`biomes` setting is normalised to true for WFC modes and reflected in the
identity.  It is host-side only: the kernel is unchanged and only the density
input to WFC changes, so the world stays infinite and order-independent.  No
palette/colour recolouring is done yet (shape/density biomes only);
definitions and weights live in `wfc3d/biomes.py`.  For `chunks`
`primitives`/`pruned`, `morton` `fields`/`csg` and `wfc-tileset` the flag is
ignored and normalised to false.

All modes stream arbitrary chunks on demand; layer modes clear the scratch
structures 2–7 per chunk, so LNH memory stays bounded by one chunk (plus WFC
seam domains in structure 1 for `hybrid`).  The mode and format are part of the
world identity: switching modes or formats resets the canonical store.
Existing `chunks`/`wfc` databases keep their legacy identity and resume
unchanged.  Morton `hierarchical` adds `hier_version` (1) and WFC fields to
the Morton identity.  `biomes` adds `"biomes": true` to the identity only when
enabled for `chunks` `wfc`/`hybrid` or `morton` `hierarchical` (default false
is omitted, so legacy identities are unchanged); other formats/modes ignore it.

The kernel is split into modules and built as separate images per profile
(`wfc`, `wfc_canopy`, `hier`, `hybrid`, `hybrid_canopy`, `primitives`,
`primitives_canopy`, `pruned`, `pruned_canopy`, `morton`, ...).  The generator loads only the image needed for the current
format/mode/field/canopy flag and reloads the GPC kernel when a settings change
requires a different module set; changes such as seed, solidity, attempts or CSG
preset keep the loaded image.

```bash
# Show the LNH-only primitives world in the browser:
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  ./world-server/world-server-service start --allow-insecure --host 0.0.0.0 \
  --preset grove --field plateaus --mode primitives --csg-preset garden

# Pruned candidate scaffold + erosion + LNH BFS pruning:
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  ./world-server/world-server-service start --allow-insecure --host 0.0.0.0 \
  --preset grove --field plateaus --mode pruned --csg-preset lattice

# Morton hierarchical two-level WFC with biome-blended density:
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  ./world-server/world-server-service start --allow-insecure --host 0.0.0.0 \
  --format morton --mode hierarchical --preset caves --field caverns --biomes

# Floating WFC tileset gallery (CPU-only, no GPC needed):
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  ./world-server/world-server-service start --allow-insecure --host 0.0.0.0 \
  --format wfc-tileset --mode fine --preset caves

# Or start normally and switch Format/Mode to wfc-tileset fine/macro, morton
# hierarchical, or chunks "hybrid" / "primitives" / "pruned" in the admin
# panel.
```

## Run

Dependencies: `aiohttp`, `numpy` (see `requirements.txt`), plus the existing
project requirements for the GPC kernel (`gpc64io`, RISC-V toolchain, `cpp`).
The kernel is rebuilt and loaded on startup unless `--no-build` is passed.
Only one process may own the GPC: stop Jupyter kernels / other servers first.

```bash
# Local / trusted LAN: password and chunks are NOT encrypted.
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure --host 0.0.0.0 --port 8765

# Behind a TLS reverse proxy (recommended for anything non-local):
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --trusted-proxy --host 127.0.0.1 --port 8765
```

### Ephemeral mode (no disk, default)

The server is ephemeral by default: it keeps the whole canonical world in
process RAM and never opens SQLite or creates the DB directory/files.  Pass
`--no-ephemeral` to persist to SQLite:

```bash
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure
# Persistent SQLite world instead:
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure --no-ephemeral
```

In this mode startup ignores the stored DB (and `--db`), uses CLI flags/defaults
for the world, and does not read `data/world.sqlite3`.  Admin reset/settings
still work in memory; shutting down loses all chunks and admin changes.
Generated chunks stay in the in-memory canonical store until reset/exit, so RAM
use grows with the number of unique chunks visited.  `--ephemeral` and
`--reset-db` cannot be combined (so `--reset-db` needs `--no-ephemeral`).  The
statistics panel shows storage mode `memory` and the in-memory canonical chunk
count/bytes.

### Background service helper

`world-server/world-server-service` manages a detached server process, similar
to `graphdb-service` on the GPC host.  Arguments after `start` are passed
through to `server.py`; state and logs are kept in
`/tmp/wfc-world-server-<uid>/` (override with `WFC_SERVICE_STATE`):

```bash
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  ./world-server/world-server-service start --allow-insecure --host 0.0.0.0
./world-server/world-server-service status
./world-server/world-server-service logs
./world-server/world-server-service stop
```

Open `http://localhost:8765/` (or the proxy URL).  The user password comes from
`WFC_SERVER_PASSWORD`, `--password-file FILE`, or `--password` (visible in the
process list; for tests only).  The separate admin password comes from
`WFC_ADMIN_PASSWORD`, `--admin-password-file FILE`, or `--admin-password`.
If no admin password is configured, admin actions are disabled and a warning
is logged; if both passwords are equal the server refuses to start.  The
canonical SQLite store (with `--no-ephemeral`) defaults to
`world-server/data/world.sqlite3`.

### TLS and reverse proxy

The server itself speaks plain HTTP/WS; TLS is left to a reverse proxy.  By
default WebSocket authentication is refused unless the request looks like
HTTPS.  Two ways to allow it:

- `--allow-insecure`: accept plain HTTP/WS (local testing, trusted LAN).
- `--trusted-proxy`: trust `X-Forwarded-Proto` and `X-Forwarded-For` from the
  proxy.  Requests with `X-Forwarded-Proto: https` are accepted; plain ones
  are still refused.  The proxy must preserve the public `Host` header.

Example Caddy (`Caddyfile`):

```
world.example.com {
    reverse_proxy 127.0.0.1:8765
}
```

Caddy sets `X-Forwarded-Proto` and preserves `Host` automatically.  Example
nginx:

```nginx
location / {
    proxy_pass http://127.0.0.1:8765;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-For $remote_addr;
}
```

The password is sent as the first WebSocket message, so it is only protected
by TLS; with `--allow-insecure` it travels in clear text.  Failed logins are
rate-limited per IP (5 failures / 60 s -> 60 s lockout by default).  Browser
WebSocket connections with an `Origin` header must be same-origin.  The page
and static assets are public; chunks, statistics and generation are only sent
after successful auth.  Reloading the page asks for the password again.

## Admin

Logging in with the admin password gives the same world view plus an **Admin**
panel (the role is sent in the `welcome` message; the server enforces every
admin action, so hiding the panel is not the security boundary).  Admin can:

- **Reset world** — wipe the SQLite database file (delete it and recreate an
  empty store with the current settings), clear the GPC LNH/tileset state and
  all caches, then tell every connected client to clear its view and
  resubscribe.  Settings stay the same.  A chunk already being solved on the
  GPC is allowed to finish first, then everything is cleared.
- **Live runtime settings** — the main Admin panel holds `view_radius`,
  `view_height`, `memory_chunks` and `lnh_chunks`.  **Apply settings** sends
  only these runtime limits and applies them live without a reset: the
  canonical store, generated chunks, caches and LNH contents are kept, and
  connected clients immediately add/remove chunks for the new view radius or
  height.
- **World gen settings** — a button in the Admin panel opens a modal with a
  top-level **Format** selector (`chunks`, `morton` or `wfc-tileset`) followed
  by `preset`, `field`, `canopy`, `biomes`, `mode`, `seed`, `solidity`,
  `attempts` and `csg_preset`.  `seed` is shown and sent except for
  `wfc-tileset`.
  `canopy` is an independent checkbox that enables the sweeping branch/trunk
  overlay; it replaces the old separate `canopy` density field (the terraced
  grove terrain is now the `plateaus` field).
  `biomes` is an independent checkbox (**Biomes**) shown and sent only for
  `chunks` `wfc`/`hybrid` and `morton` `hierarchical`; it is hidden/omitted
  (and normalised to false) for all other formats/modes.  Selecting field
  `mixed` checks and disables the Biomes checkbox (and the server forces
  `biomes: true`).
  Switching **Format**
  auto-selects a compatible mode and CSG preset (`chunks`: `primitives`/`spires`;
  `morton`: `fields`/`hills`; `wfc-tileset`: `fine`/hidden `garden`) and
  updates the mode and CSG preset option lists.
  For `wfc-tileset`, `preset` is shown/sent while `mode`, `seed`, `field`,
  `canopy`, `solidity`, `attempts` and `csg_preset` are hidden and omitted
  from the settings payload.
  In the `chunks` format, `wfc`/`hybrid` show `field`, `canopy`, `biomes`,
  `solidity` and `attempts` and hide/omit `csg_preset`;
  `primitives`/`pruned` show `canopy` and `csg_preset` (with a mode-dependent
  option list: `primitives`: `garden`, `spires`, `caverns`, `crystals`;
  `pruned`: `lattice`, `roots`, `coral`, `ruins`) and hide/omit the WFC-only
  fields (`field`, `solidity`, `attempts`).
  In the `morton` format, `mode` lists `fields`, `csg`, `graph`,
  `percolation`, `regions` and `hierarchical`.  For all non-hierarchical
  modes, `seed` and `solidity` are shown/sent, `field`/`canopy`/`attempts` are
  hidden and omitted, and `csg_preset` is shown with the mode-specific morton
  list (`fields`: `hills`, `caverns`; `csg`: `garden`, `spires`; `graph`:
  `chambers`, `bridges`; `percolation`: `caverns`, `channels`; `regions`:
  `hills`, `caverns`).  For `hierarchical`, `field`, `biomes`, `solidity` and
  `attempts` are shown/sent and `canopy`/`csg_preset` are hidden/omitted.
  `preset` remains because it still selects
  the palette/atmosphere.  **Apply & Reset** always resets the world, even if no
  value changed (the database identity changes when generation settings
  differ; `preset`/`field` reload the tileset).  **Cancel** (also
  Escape/backdrop) discards edits and closes the modal without sending
  anything.  The modal is populated from the current `welcome`/`world_update`
  world state; server-side validation errors are shown inside it and keep it
  open so the admin can fix them.  Invalid values are rejected without
  touching the current world.
- **Shut down server** — notify all clients, stop accepting new work and send
  SIGTERM to the server process so aiohttp shuts down gracefully and releases
  the GPC.

While an admin reset/settings change is running, new generation jobs pause;
connected users automatically reconnect/resync after the reset.  A shutdown
stops clients from reconnecting.

## World configuration and limits

All flags are fixed for the lifetime of the server (clients cannot change the
shared world):

| flag | default | meaning |
|---|---|---|
| `--format` | `chunks` | chunk-source format (`chunks` per-chunk WFC/LNH layers, `morton` global Morton-key LNH world, `wfc-tileset` CPU-only floating WFC tileset gallery) |
| `--preset` | `grove` | tileset preset (`caves`, `islands`, `terrain`, `spires`, `arches`, `grove`); selects the tileset shown by `wfc-tileset` |
| `--field` | `caverns` | density field (`uniform`, `terrain`, `caverns`, `islands`, `spires`, `plateaus`, `mixed`); `mixed` switches terrain families across biome regions and forces `biomes` on; ignored by `morton` `fields`/`csg`/`graph`/`percolation`/`regions` and `wfc-tileset`, used by `morton` `hierarchical` |
| `--canopy` / `--no-canopy` | off | enable/disable the sweeping canopy overlay for all `chunks` modes (`wfc`, `hybrid`, `primitives`, `pruned`); independent of the density field (ignored by `morton` and `wfc-tileset`) |
| `--biomes` / `--no-biomes` | off (or stored world) | enable/disable regional biome variation of the density field for WFC-backed generators (`chunks` `wfc`/`hybrid`, `morton` `hierarchical`); ignored and normalised to false by `chunks` `primitives`/`pruned`, `morton` `fields`/`csg`/`graph`/`percolation`/`regions` and `wfc-tileset` |
| `--mode` | `primitives` (`chunks`) / `fields` (`morton`) / `fine` (`wfc-tileset`) | `chunks`: `wfc`, `hybrid`, `primitives`, `pruned`; `morton`: `fields`, `csg`, `graph`, `percolation`, `regions`, `hierarchical`; `wfc-tileset`: `fine`, `macro` |
| `--seed` | `20260214` | world seed (WFC/canopy, seeded CSG presets and morton worlds); ignored by `wfc-tileset` |
| `--solidity` | `0.30` | density field solidity (also morton solidity); ignored by `wfc-tileset` |
| `--attempts` | `4` | attempts per seam-tolerance step; ignored by `morton` `fields`/`csg`/`graph`/`percolation`/`regions` and `wfc-tileset`, used by `morton` `hierarchical` |
| `--csg-preset` | `spires` for `primitives`, otherwise mode default | `chunks` `primitives`: `spires` (default), `garden`, `caverns`, `crystals`; `chunks` `pruned`: `lattice` (default), `roots`, `coral`, `ruins`; `morton` `fields`: `hills` (default), `caverns`; `morton` `csg`: `garden` (default), `spires`; `morton` `graph`: `chambers` (default), `bridges`; `morton` `percolation`: `caverns` (default), `channels`; `morton` `regions`: `hills` (default), `caverns`; ignored by `morton` `hierarchical` and `wfc-tileset` |
| `--view-radius` | `5` | horizontal (XZ) chunk radius around each camera, `0..12`; fractional values allowed (with height 5: radius 0 = 11 chunks, 1 = 55, 2 = 143, 5 = 891) |
| `--view-height` | `5` | vertical (Y) chunk half-height around each camera, `0..12`; fractional values allowed (with radius 0: height 0 = 1 chunk, 2 = 5) |
| `--memory-chunks` | `2000` | hot voxel payloads kept in server RAM |
| `--lnh-chunks` | `2000` | chunks kept in GPC LNH as seam constraints (notebook value) |
| `--db` | `world-server/data/world.sqlite3` | SQLite canonical store |
| `--reset-db` | off | wipe the store before starting and use CLI settings/defaults |
| `--ephemeral` / `--no-ephemeral` | on | keep canonical chunks in RAM only; no DB/files touched (`--no-ephemeral` enables SQLite persistence) |
| `--kernel-dir` | `kernel/` | kernel sources / image |
| `--device` | `$GPC_DEVICE` | GPC device path |
| `--stats-interval` | `1.0` | seconds between statistics broadcasts |
| `--no-build` | off | do not rebuild the kernel before loading |

`--lnh-chunks` mirrors the notebook's `World(max_chunks=2000)`: the most
recently generated chunks stay in the kernel's LNH and constrain new
neighbours.  Chunks loaded from disk are served without touching the kernel
and do not become seam constraints (same as after a notebook restart).  The
RAM cache and LNH retention are independent: evicting either never deletes the
canonical chunk from disk.

The SQLite database records the world identity and the full admin-editable
settings (including `format`, `mode`, `canopy`, `biomes`, `csg_preset`,
`view_radius`, `view_height`, `memory_chunks`, `lnh_chunks`).  For `chunks`
worlds the identity keeps the
legacy fields (`preset`, `field`, `seed`, `solidity`, `attempts`, plus
`canopy: true` when the overlay is enabled for any `chunks` mode, `biomes:
true` when biomes are enabled for `wfc`/`hybrid`, `mode`
unless it is the legacy baseline `wfc`, `csg_version` (currently 6; bumping
`CSG_GEOMETRY_VERSION` changes the identity so old cached seeded-preset chunks
are not reused) for all seeded presets in `primitives`/`pruned`, and
`csg_preset` when it is not the
baseline preset for its mode (`garden` for `primitives`, `lattice` for
`pruned`; the fresh `primitives` default `spires` is therefore recorded
explicitly)) with no `format` key, so existing databases resume unchanged as
`chunks`.  For `morton` `fields`/`csg` worlds the identity records
`format: "morton"`, `preset`, `seed`, `field_args.solidity`, `mode`,
`csg_preset` and `morton_version`; for `morton` `graph`/`percolation`/`regions`
it records the same fields with `graph_version` (1) instead of
`morton_version`; for `morton` `hierarchical` it records
`format: "morton"`, `preset`, `field`, `seed`, `field_args.solidity`,
`attempts`, `mode: "hierarchical"` and `hier_version` (1), without
`csg_preset`, plus `biomes: true` only when biomes are enabled.  For
`wfc-tileset` the identity records `format: "wfc-tileset"`,
`preset`, `mode: "fine"|"macro"` and `gallery_version` (1); its field, seed,
solidity, attempts and CSG preset do not affect the identity.  On restart,
world flags are optional: without them the
server resumes the settings stored in the DB, so admin changes survive a
restart.  Runtime-limit flags (`--view-radius`, `--view-height`,
`--memory-chunks`, `--lnh-chunks`) may override the stored values while
resuming the same world.
Passing generation flags (`--format`, `--preset`, `--field`, `--canopy`,
`--biomes`, `--mode`, `--seed`, `--solidity`, `--attempts`, `--csg-preset`)
that describe a different world than the DB is refused; use `--reset-db` to
wipe the DB and start fresh from the CLI flags/defaults, or use another `--db`.

## Storage, determinism and scheduling

- **Canonical store.**  A chunk is generated once and stored immutably in
  SQLite (WAL mode).  In the `morton` format, the `wfc-tileset` gallery and
  the `chunks` final-voxel modes (`hybrid`/`primitives`/`pruned`) the row holds
  the final 4096-byte voxel payload; in `chunks` `wfc` mode it holds 512 tile
  ids (voxels are derived on read).  The browser protocol is always 16³ voxel
  payloads for all formats.  A chunk is never regenerated, so eviction,
  restarts and concurrent users cannot change a chunk a client has already
  seen.
- **RAM cache.**  LRU of 4096-byte voxel payloads, bounded by
  `--memory-chunks`; hits/misses/evictions are reported.
- **Location sharing.**  Every user (admin or not) has **Copy location** and
  **Go to location** buttons in the viewport panel.  Copy puts the current
  position and view rotation on the clipboard as JSON
  (`{"eye":[x,y,z],"forward":[fx,fy,fz]}`); Go opens an input to paste such a
  location and teleports the camera there, immediately updating the server-side
  view and look direction.  Next to them, the **WASD: horizontal /
  WASD: camera-relative** toggle (available to every user) locks WASD movement
  to the horizontal XZ plane at a constant Y; horizontal is the default and
  clicking switches to camera-relative movement; Q/E still move vertically.
- **Per-user views.**  A camera message describes a chunk; the server keeps
  a vertical cylinder around it: chunks within horizontal (X/Z) Euclidean
  distance `view-radius` and vertical (Y) offset `view-height`.  Both are
  independent, fractional values work, and `view-radius` changes only the
  XZ footprint while `view-height` limits only `dy`.  It sends missing chunks
  and sends `remove` for chunks that left the cylinder.  Chunks already in
  RAM/disk are sent immediately.  Only missing chunks are scheduled.  Changing
  either setting live updates every connected user's view in place.  The
  browser viewer's `drawDistance` and `fogFar` are expanded automatically to
  cover the farthest cylinder corner
  (`sqrt(2 * view-radius² + view-height²)`), so chunks out to the selected
  limits are actually drawn.
- **Round-robin scheduler with view priority.**  The single GPC worker handles
  one chunk at a time.  At each step the next session (cyclically after the
  last served one) contributes its highest-priority missing chunk: chunks in
  front of that user's camera (when a look direction is known) are queued
  ahead of chunks behind it, and near chunks come before far ones.  Turning in
  place updates the priority order even without crossing a chunk boundary.
  Concurrent requests for the same chunk produce one generation; every
  interested session receives it.  Failed chunks are reported once and skipped
  for a cooldown instead of spinning.
- **Stats.**  Every `--stats-interval` seconds (and right after login) clients
  receive sessions, current GPC chunk, queue length, generation counters,
  last chunk time and running averages over the last 10/25/100 chunks
  (`generation.avg_ms`), RAM cache usage/limit/bytes/hits/misses/evictions,
  storage mode (`disk`/`memory`) with canonical chunks/payload bytes/total
  bytes, plus DB and WAL byte breakdowns in disk mode (omitted in ephemeral
  mode; collected from a metadata snapshot and file stats; cheap), LNH
  chunks/limit/cells (plus mode, composed layer records and last-chunk CSG
  cycles in layer modes) and uptime.  The page renders these in
  the statistics panel.  The browser also sends a `ping` every 2 seconds and
  shows the average round-trip time of the last 3 `pong` replies there.

## Protocol (version 1)

Endpoint: `ws` relative to the page URL (so the client also works when the
page is served under a subpath; at the domain root this is `/ws`).  The first
client frame must be JSON text:

```json
{"type":"auth","password":"..."}
```

Before authentication the server sends nothing else and closes after
`--auth-timeout` (10 s).  On success it sends `welcome` (world metadata,
256-entry palette, viewer environment) and `stats`.  On failure it sends
`{"type":"auth_error","message":"..."}` and closes with code 4401 (4400 bad
first frame, 4408 timeout, 4429 rate-limited).

Client -> server JSON:

- `{"type":"camera","chunk":[cx,cy,cz],"eye":[x,y,z],"forward":[x,y,z]}` —
  camera moved to a new chunk or turned; `forward` is an optional look vector
  used to prioritize chunks in front of the camera.  The eye is informational.
  Coordinates are int32 chunk indices in the kernel's ±32767 range.
- `{"type":"admin","action":"reset_world"}` — admin only.
- `{"type":"admin","action":"set_settings","settings":{"seed":99,...}}` — admin
  only; partial patches are allowed.  A patch that changes only runtime limits
  (`view_radius`, `view_height`, `memory_chunks`, `lnh_chunks`) is applied
  without a reset.
  Add optional `"reset": true` to force a world reset even when the resulting
  world identity is unchanged (used by **Apply & Reset**); the reply message
  is `Settings applied; world reset.`.  For `primitives`, pass
  `"csg_preset": "garden"|"spires"|"caverns"|"crystals"`; for `pruned`, pass
  `"csg_preset": "lattice"|"roots"|"coral"|"ruins"`; for `morton` `fields`,
  pass `"csg_preset": "hills"|"caverns"`; for `morton` `csg`, pass
  `"csg_preset": "garden"|"spires"`; for `morton` `graph`, pass
  `"csg_preset": "chambers"|"bridges"`; for `morton` `percolation`, pass
  `"csg_preset": "caverns"|"channels"`; for `morton` `regions`, pass
  `"csg_preset": "hills"|"caverns"`.  Pass
  `"format": "chunks"|"morton"|"wfc-tileset"` to switch formats; when
  format/mode changes without `csg_preset`, the new format/mode default is
  selected.  For `wfc-tileset`, pass `"preset"` (and optionally legacy
  `"mode": "fine"|"macro"`; both boards are always shown);
  seed/field/solidity/attempts/csg_preset are ignored (the admin UI omits
  them, along with mode).  Pass `"biomes": true|false` to toggle biome variation for
  `chunks` `wfc`/`hybrid` or `morton` `hierarchical`; it is normalised to
  false for other modes.  A preset from another mode/format is rejected.
- `{"type":"admin","action":"shutdown"}` — admin only.
- `{"type":"ping"}` -> `{"type":"pong"}`.

Server -> client:

- JSON `{"type":"welcome","protocol":1,"role":"user|admin","admin":false,"world":{...},"palette":[...],"env":{...}}`
  — also re-sent to every session after an admin reset/settings change.
- JSON `{"type":"admin_result","action":"...","ok":true|false,"message":"...","error":"..."}`
- JSON `{"type":"world_update","world":{...}}` — sent to every session after a
  live runtime-settings change (no view reset; the server sends chunk
  additions/removals as needed).
- JSON `{"type":"server_shutdown","message":"..."}`
- JSON `{"type":"status","busy":true,"current":[cx,cy,cz],"started":<unix>,"pending":N,"pending_chunks":[[cx,cy,cz],...],"queue":M,"generated":G,"failed":F}`
  — `pending` is how many chunks this user's view still waits for (including
  chunks currently being read from disk) and `pending_chunks` lists them
  (excluding recently failed chunks); sent on camera changes and job
  start/finish.
- JSON `{"type":"remove","chunks":[[cx,cy,cz],...]}`
- JSON `{"type":"stats", ...}` (see above)
- JSON `{"type":"chunk_error","chunk":[cx,cy,cz],"message":"..."}`
- Binary chunk frame (4112 bytes): `"WCH1"` magic, three little-endian int32
  coordinates, then 4096 material ids in `x*256 + y*16 + z` order.

The loading indicator is shown while `pending > 0` and names the chunk the
GPC is currently solving (`current`) plus the remaining count.  Empty chunks
that are still pending are drawn as semitransparent gray boxes in the view:
the chunk currently being generated on the GPC gets a stronger shade, while
chunks queued for generation are dimmer.  The statistics panel also shows GPC
activity when this user is fully loaded.

## Benchmarking

`scripts/bench_generators.py` benchmarks `GpcGenerator` directly across named
world configurations (`wfc-caves`, `wfc-grove-canopy`, `hybrid-grove`, the four
`primitives-*` CSG presets and the four `pruned-*` presets).  It does not start the server
or touch SQLite; only generation time is measured and a single optional JSON
result can be written with `--out`.

```bash
# Local emulator baseline (builds the gpc-emu shim if needed):
scripts/bench_generators_emu.sh --out /tmp/emu.json

# On a GPC machine: compare against the emulator baseline
python3 scripts/bench_generators.py --no-build --baseline /tmp/emu.json

# Compare two saved result files without a GPC
python3 scripts/bench_generators.py --compare-only /tmp/emu.json /tmp/gpc.json
```

Use `--list-configs` to see the configurations, `--configs` to select a
subset, and `--chunks` / `--repeat` to control the workload.  `--baseline -`
reads the baseline JSON from stdin.

## Tests

```bash
# from world-server/, using a Python with aiohttp + numpy
python3 -m unittest discover -s tests -t . -v
node tests/check_client.js
```

The Python tests use a fake generator/tileset (no GPC) and cover auth/TLS gate,
rate limiting, per-user loading, dedup, RAM cache eviction, storage stats,
round-robin fairness, look-direction queue priority, failure cooldown, restart
persistence, admin reset, settings validation/apply, persistence of admin
settings across restarts, the `wfc-tileset` config/identity/store and gallery
layout (fine/macro boards, non-gallery zero chunks, reconfigure, create_app
without a GPC), ephemeral mode (no files created, reset clears memory, restart
starts empty), `biomes` settings/identity/visibility rules and shutdown.
CPU-only biome checks live in `scripts/check_biomes.py`.  The Node test covers the browser
controller (auth, admin role/actions, binary chunks, loading text, reconnect,
shutdown, format-aware settings payloads including `wfc-tileset`).
For the real GPC run the server on the GPC machine and check with a browser;
`scripts/deploy.sh` includes this directory when syncing to `teracloud1`.
