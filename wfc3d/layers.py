"""Sparse LNH voxel layers, hardware CSG and LNH-only ablation modes.

The WFC solver still runs on the RISC-V core and stores chunk domains in LNH
structure 1.  This module adds a second, sparse representation:

  struct 2  BASE    solid voxels (key -> material)
  struct 3  TOP     top-facing grass shell
  struct 4  CARVE   erosion / tunnel mask
  struct 5  DETAIL  canopy / vines / moss
  struct 6  FINAL   composed result (also used as CSG scratch / BFS visited)
  struct 7  SCRATCH CSG scratch / BFS frontier queue

A voxel key is chunk-major with a vertical-contiguous local index:

  [ cx(16) | cy(16) | cz(16) | lx(4) | lz(4) | ly(4) ]

so one 16^3 chunk is the contiguous range ``[base, base + 0xFFF]`` and the
value is the material id.  Composition uses the hardware key-set operations
``lnh_and_sync`` / ``lnh_or_sync`` / ``lnh_not_sync``; extraction uses ordered
``lnh_nsm`` traversal.  Optional reachability pruning is an LNH BFS over the
sparse keys (``SEARCH`` / ``INS`` / ``DEL`` / ``FST`` / ``NEXT``) that keeps
only voxels connected to ground/support seeds.

Modes:
  ``hybrid``     WFC chunks (and optionally canopy) materialised into layers,
                 then composed by hardware CSG.  With grove + canopy this is
                 bit-identical to the existing world.
  ``primitives`` no WFC: tiny integer spheres/slab/tunnels are emitted on the
                 GPC and composed by LNH (optionally with the canopy overlay
                 in DETAIL).  This isolates what LNH itself contributes.
  ``pruned``     its own set of dense seeded candidate scaffolds/network
                 presets (lattice/roots/coral/ruins) with carved/eroded
                 moats and voids, optionally with the canopy overlay, then the
                 LNH BFS reachability pass on FINAL keeps only pieces connected
                 to ground/chunk boundaries and deletes the severed islands.
  ``external``   the host uploads arbitrary (16,16,16) material arrays into
                 layers; the kernel only stores/composes/extracts them.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .world import CHUNK_VOX, World, chunks_around

# LNH structure map (structure 0 is reserved/empty; 1 is the WFC world).
S_WFC = 1
S_BASE = 2
S_TOP = 3
S_CARVE = 4
S_DETAIL = 5
S_FINAL = 6
S_SCRATCH = 7

# Hardware set operation ids used by the layer_csg handler.
OP_AND = 0
OP_OR = 1
OP_NOT = 2

# Integer CSG geometry presets emitted by the kernel in primitives mode
# (indices must match kernel/sw-kernel/src/primitives.hxx).
CSG_PRESETS = ("garden", "spires", "caverns", "crystals")
CSG_PRESET_INDEX = {name: i for i, name in enumerate(CSG_PRESETS)}

# Separate candidate-scaffold presets for pruned mode (indices must match
# kernel/sw-kernel/src/pruned_geom.hxx).  These are carved/eroded and then
# filtered by the LNH BFS reachability pass.
PRUNED_PRESETS = ("lattice", "roots", "coral", "ruins")
PRUNED_PRESET_INDEX = {name: i for i, name in enumerate(PRUNED_PRESETS)}

ALL_CSG_PRESETS = CSG_PRESETS + PRUNED_PRESETS
CSG_PRESETS_BY_MODE = {
    "primitives": CSG_PRESETS,
    "pruned": PRUNED_PRESETS,
}
DEFAULT_CSG_PRESETS = {
    "primitives": CSG_PRESETS[0],
    "pruned": PRUNED_PRESETS[0],
}


def csg_presets_for_mode(mode: str) -> tuple[str, ...]:
    """Geometry preset names valid for a layer mode.

    WFC-backed modes ignore CSG presets but accept the union for backwards
    compatibility with stored settings.
    """
    if mode in CSG_PRESETS_BY_MODE:
        return CSG_PRESETS_BY_MODE[mode]
    return ALL_CSG_PRESETS


def default_csg_preset(mode: str) -> str:
    return DEFAULT_CSG_PRESETS.get(mode, CSG_PRESETS[0])

LAYER_NAMES = {
    S_WFC: "wfc",
    S_BASE: "base",
    S_TOP: "top",
    S_CARVE: "carve",
    S_DETAIL: "detail",
    S_FINAL: "final",
    S_SCRATCH: "scratch",
}

_DIRS6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_BOUNDARY_MASK = np.zeros((CHUNK_VOX, CHUNK_VOX, CHUNK_VOX), dtype=bool)
_BOUNDARY_MASK[0, :, :] = True
_BOUNDARY_MASK[-1, :, :] = True
_BOUNDARY_MASK[:, 0, :] = True
_BOUNDARY_MASK[:, -1, :] = True
_BOUNDARY_MASK[:, :, 0] = True
_BOUNDARY_MASK[:, :, -1] = True


def reference_reachable(chunks: dict[tuple[int, int, int], np.ndarray], *,
                        seed_y: int, boundary: bool = False
                        ) -> dict[tuple[int, int, int], np.ndarray]:
    """NumPy/Python reference for the kernel's LNH BFS pruning.

    ``chunks`` maps chunk coordinates to a 16^3 material array indexed
    ``[lx, ly, lz]``.  Returns a dict of boolean reachability masks.  Seeds are
    occupied voxels with global ``wy <= seed_y`` (and, if ``boundary``, voxels
    on any chunk face).  Connectivity is 6-neighbour and may cross chunk
    boundaries when both chunks are present in ``chunks``.
    """
    occupied: dict[tuple[int, int, int], np.ndarray] = {}
    visited: dict[tuple[int, int, int], np.ndarray] = {}
    queue: deque[tuple[int, int, int, int, int, int]] = deque()
    for coords, vox in chunks.items():
        c = tuple(int(v) for v in coords)
        arr = np.asarray(vox)
        if arr.shape != (CHUNK_VOX, CHUNK_VOX, CHUNK_VOX):
            raise ValueError(f"chunk {c} must be 16^3, got {arr.shape}")
        occ = arr != 0
        occupied[c] = occ
        visited[c] = np.zeros_like(occ, dtype=bool)
        cx, cy, cz = c
        ys = np.arange(CHUNK_VOX) + cy * CHUNK_VOX
        seeds = occ & (ys[None, :, None] <= int(seed_y))
        if boundary:
            seeds = seeds | (occ & _BOUNDARY_MASK)
        for lx, ly, lz in np.argwhere(seeds):
            lx, ly, lz = int(lx), int(ly), int(lz)
            if not visited[c][lx, ly, lz]:
                visited[c][lx, ly, lz] = True
                queue.append((cx, cy, cz, lx, ly, lz))
    while queue:
        cx, cy, cz, lx, ly, lz = queue.popleft()
        for dx, dy, dz in _DIRS6:
            nx, ny, nz = lx + dx, ly + dy, lz + dz
            ncx, ncy, ncz = cx, cy, cz
            if nx < 0:
                nx += CHUNK_VOX; ncx -= 1
            elif nx >= CHUNK_VOX:
                nx -= CHUNK_VOX; ncx += 1
            if ny < 0:
                ny += CHUNK_VOX; ncy -= 1
            elif ny >= CHUNK_VOX:
                ny -= CHUNK_VOX; ncy += 1
            if nz < 0:
                nz += CHUNK_VOX; ncz -= 1
            elif nz >= CHUNK_VOX:
                nz -= CHUNK_VOX; ncz += 1
            nc = (ncx, ncy, ncz)
            occ = occupied.get(nc)
            if occ is None or not occ[nx, ny, nz]:
                continue
            vis = visited[nc]
            if vis[nx, ny, nz]:
                continue
            vis[nx, ny, nz] = True
            queue.append((ncx, ncy, ncz, nx, ny, nz))
    return visited


def reference_reachable_chunk(vox: np.ndarray, coords=(0, 0, 0), *,
                              seed_y: int = 2, boundary: bool = False
                              ) -> np.ndarray:
    """Reference reachability mask for one chunk."""
    c = tuple(int(v) for v in coords)
    return reference_reachable({c: vox}, seed_y=seed_y, boundary=boundary)[c]


@dataclass
class LayerChunk:
    coords: tuple[int, int, int]


class LayeredWorld:
    """A sparse LNH layer world with hardware CSG composition."""

    def __init__(self, kernel, tileset, *, seed: int = 1,
                 field: str = "plateaus", field_args: dict | None = None,
                 mode: str = "hybrid", use_wfc: bool | None = None,
                 use_canopy: bool | None = None, canopy: bool | None = None,
                 biomes: bool = False,
                 max_chunks: int = 10000,
                 attempts: int = 4, prune: bool | None = None,
                 prune_seed_y: int = 2, prune_boundary: bool | None = None,
                 csg_preset: str | int | None = None):
        if mode not in ("hybrid", "primitives", "pruned", "external"):
            raise ValueError(f"unknown mode {mode!r}")
        allowed_presets = csg_presets_for_mode(mode)
        if csg_preset is None:
            csg_preset = default_csg_preset(mode)
        if isinstance(csg_preset, bool):
            raise ValueError(f"unknown csg_preset {csg_preset!r}")
        if isinstance(csg_preset, int):
            if not 0 <= csg_preset < len(allowed_presets):
                raise ValueError(f"unknown csg_preset index {csg_preset!r} "
                                 f"for mode {mode!r}")
            csg_preset = allowed_presets[csg_preset]
        if csg_preset not in allowed_presets:
            raise ValueError(
                f"unknown csg_preset {csg_preset!r} for mode {mode!r}; "
                f"available: " + ", ".join(allowed_presets))
        self.kernel = kernel
        self.tileset = tileset
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.field = field
        self.field_args = dict(field_args or {})
        self.biomes = bool(biomes)
        self.mode = mode
        self.csg_preset = csg_preset
        if mode == "pruned":
            self.csg_preset_index = PRUNED_PRESET_INDEX[csg_preset]
        elif mode == "primitives":
            self.csg_preset_index = CSG_PRESET_INDEX[csg_preset]
        else:
            self.csg_preset_index = CSG_PRESET_INDEX.get(csg_preset, 0)
        # The ``pruned`` mode enables BFS pruning and boundary seeds by
        # default; callers can override either explicitly.
        self.prune = (mode == "pruned") if prune is None else bool(prune)
        self.prune_seed_y = int(prune_seed_y)
        self.prune_boundary = ((mode == "pruned") if prune_boundary is None
                               else bool(prune_boundary))
        if mode == "hybrid":
            self.use_wfc = True if use_wfc is None else bool(use_wfc)
            if use_canopy is None and canopy is not None:
                use_canopy = canopy
            self.use_canopy = ((field == "canopy") if use_canopy is None
                               else bool(use_canopy))
            if not self.use_wfc and not self.use_canopy:
                raise ValueError("hybrid mode needs WFC and/or canopy enabled")
        elif mode in ("primitives", "pruned"):
            self.use_wfc = False
            if use_canopy is None and canopy is not None:
                use_canopy = canopy
            self.use_canopy = bool(use_canopy) if use_canopy is not None else False
        else:
            self.use_wfc = False
            self.use_canopy = False
        self.max_chunks = int(max_chunks)
        self.attempts = int(attempts)
        self._coords: list[tuple[int, int, int]] = []
        self._vox: dict[tuple[int, int, int], np.ndarray] = {}
        self._found: dict[tuple[int, int, int], int] = {}
        self._chunks: dict[tuple[int, int, int], LayerChunk] = {}
        self.wfc_world: World | None = None
        self.csg_steps: list[dict] = []
        self.prune_stats: dict | None = None
        self.emit_counts: dict[str, int] = {}
        self.stats = {"generated": 0, "reused": 0, "evicted": 0,
                      "lookups": 0, "steps": 0, "csg_cycles": 0,
                      "emit_records": 0, "prune_cycles": 0,
                      "pruned": 0, "kept": 0, "prune_searches": 0,
                      "prune_inserts": 0}

    # -- lifecycle ----------------------------------------------------------
    def clear(self) -> None:
        self.kernel.layer_clear(0)
        self._coords = []
        self._vox.clear()
        self._found.clear()
        self._chunks.clear()
        self.csg_steps = []
        self.prune_stats = None
        self.emit_counts = {}
        self.stats.update({"generated": 0, "reused": 0, "evicted": 0,
                           "lookups": 0, "steps": 0, "csg_cycles": 0,
                           "emit_records": 0, "prune_cycles": 0,
                           "pruned": 0, "kept": 0, "prune_searches": 0,
                           "prune_inserts": 0})

    def layer_counts(self) -> dict[str, int]:
        counts = self.kernel.layer_stats()
        return {LAYER_NAMES[s]: int(counts[s - 1]) for s in range(1, 8)}

    # -- generation / emission ---------------------------------------------
    def generate_region(self, coords, *, progress=None) -> list[LayerChunk]:
        """Emit all layers for ``coords``, run hardware CSG, cache chunks."""
        self.clear()
        coords = [tuple(int(v) for v in c) for c in coords]
        self._coords = coords

        if self.mode == "hybrid":
            if self.use_wfc:
                # Start from a clean WFC structure so the generated chunks
                # depend only on seed/order, not on whatever was left in LNH 1.
                self.kernel.init_tileset(self.tileset)
                world = World(self.kernel, self.tileset, seed=self.seed,
                              field=self.field, field_args=self.field_args,
                              max_chunks=self.max_chunks, attempts=self.attempts,
                              use_canopy=self.use_canopy, biomes=self.biomes)
                world.generate_region(coords, progress=progress)
                self.wfc_world = world
                self.stats["lookups"] += world.stats.get("lookups", 0)
                self.stats["steps"] += world.stats.get("steps", 0)
                n = 0
                for i, c in enumerate(coords):
                    status, count = self.kernel.layer_emit_wfc(*c)
                    if status:
                        raise RuntimeError(f"layer_emit_wfc failed: {status}")
                    n += count
                    if progress:
                        progress(i + 1, len(coords))
                self.emit_counts["wfc"] = n
            if self.use_canopy:
                n = 0
                for c in coords:
                    status, count = self.kernel.layer_emit_canopy(*c, self.seed)
                    if status:
                        raise RuntimeError(f"layer_emit_canopy failed: {status}")
                    n += count
                self.emit_counts["canopy"] = n
        elif self.mode in ("primitives", "pruned"):
            emit = (self.kernel.layer_emit_primitives
                    if self.mode == "primitives"
                    else self.kernel.layer_emit_pruned)
            emit_name = ("layer_emit_primitives"
                         if self.mode == "primitives" else "layer_emit_pruned")
            totals = [0, 0, 0, 0]
            for c in coords:
                status, b, t, ca, d = emit(
                    *c, self.seed, preset=self.csg_preset_index)
                if status:
                    raise RuntimeError(f"{emit_name} failed: {status}")
                for i, v in enumerate((b, t, ca, d)):
                    totals[i] += v
            self.emit_counts = dict(zip(("base", "top", "carve", "detail"), totals))
            if self.use_canopy:
                n = 0
                for c in coords:
                    status, count = self.kernel.layer_emit_canopy(*c, self.seed)
                    if status:
                        raise RuntimeError(f"layer_emit_canopy failed: {status}")
                    n += count
                self.emit_counts["canopy"] = n
        else:  # external: layers are expected to be loaded before compose()
            pass

        self.stats["emit_records"] = int(sum(self.emit_counts.values()))
        self.compose()
        if self.prune:
            self.prune_layer()
        self._chunks = {c: LayerChunk(c) for c in coords}
        self.stats["generated"] = len(coords)
        return [self._chunks[c] for c in coords]

    def generate_chunk(self, coords, *, wfc_world: World | None = None) -> dict:
        """Emit, CSG-compose and cache one chunk for streaming use.

        Unlike :meth:`generate_region`, this keeps existing WFC domains in LNH
        structure 1 (and ``wfc_world``'s seam constraints) intact, clears only
        the scratch layers 2..7, and returns metadata for the chunk.  Call
        :meth:`payload` to extract the composed 16^3 material array.
        """
        coords = tuple(int(v) for v in coords)
        self.kernel.layer_clear(0)
        self._coords = [coords]
        self._vox.clear()
        self._found.clear()
        self._chunks = {coords: LayerChunk(coords)}
        self.csg_steps = []
        self.emit_counts = {}
        meta: dict = {"tolerance": 0, "attempts": 1, "mode": self.mode}

        if self.mode == "hybrid":
            if self.use_wfc:
                world = wfc_world if wfc_world is not None else self.wfc_world
                if world is None:
                    world = World(
                        self.kernel, self.tileset, seed=self.seed,
                        field=self.field, field_args=self.field_args,
                        max_chunks=self.max_chunks, attempts=self.attempts,
                        use_canopy=self.use_canopy, biomes=self.biomes,
                    )
                chunk = world.generate(coords)
                self.wfc_world = world
                meta["tolerance"] = int(chunk.tolerance)
                meta["attempts"] = int(chunk.attempts)
                status, count = self.kernel.layer_emit_wfc(*coords)
                if status:
                    raise RuntimeError(f"layer_emit_wfc failed: {status}")
                self.emit_counts["wfc"] = int(count)
            if self.use_canopy:
                status, count = self.kernel.layer_emit_canopy(*coords, self.seed)
                if status:
                    raise RuntimeError(f"layer_emit_canopy failed: {status}")
                self.emit_counts["canopy"] = int(count)
        elif self.mode in ("primitives", "pruned"):
            if self.mode == "primitives":
                status, b, t, c, d = self.kernel.layer_emit_primitives(
                    *coords, self.seed, preset=self.csg_preset_index)
                emit_name = "layer_emit_primitives"
            else:
                status, b, t, c, d = self.kernel.layer_emit_pruned(
                    *coords, self.seed, preset=self.csg_preset_index)
                emit_name = "layer_emit_pruned"
            if status:
                raise RuntimeError(f"{emit_name} failed: {status}")
            self.emit_counts = dict(zip(
                ("base", "top", "carve", "detail"),
                (int(b), int(t), int(c), int(d)),
            ))
            if self.use_canopy:
                status, count = self.kernel.layer_emit_canopy(*coords, self.seed)
                if status:
                    raise RuntimeError(f"layer_emit_canopy failed: {status}")
                self.emit_counts["canopy"] = int(count)
            meta["csg_preset"] = self.csg_preset
        # external mode: layers are expected to be loaded before compose().

        self.stats["emit_records"] = int(sum(self.emit_counts.values()))
        self.compose()
        if self.prune:
            pstats = self.prune_layer(coords=coords)
            meta["prune_cycles"] = int(pstats["cycles"])
            meta["pruned"] = int(pstats["pruned"])
            meta["kept"] = int(pstats["kept"])
        self.stats["generated"] += 1
        if self.csg_steps:
            meta["csg_cycles"] = int(sum(s["cycles"] for s in self.csg_steps))
            meta["csg_records"] = int(self.csg_steps[-1]["records"])
        return meta

    def load_layer(self, struct: int, coords, vox: np.ndarray) -> int:
        """Upload one host-provided (16,16,16) array into layer ``struct``."""
        cx, cy, cz = (int(v) for v in coords)
        status, count = self.kernel.layer_load(struct, cx, cy, cz, vox)
        if status:
            raise RuntimeError(f"layer_load failed: {status}")
        self._vox.clear()
        return count

    def compose(self) -> list[dict]:
        """Run the three hardware CSG steps; final world lands in struct 6.

        1. OR(TOP, BASE)      -> grass overrides base on overlapping keys
        2. NOT(..., CARVE)    -> carve tunnels / erosion
        3. OR(..., DETAIL)    -> add canopy/vines where terrain is absent
        """
        steps = []
        plan = (
            ("top_over_base", OP_OR, S_TOP, S_BASE, S_FINAL),
            ("carve", OP_NOT, S_FINAL, S_CARVE, S_SCRATCH),
            ("add_detail", OP_OR, S_SCRATCH, S_DETAIL, S_FINAL),
        )
        for name, op, a, b, r in plan:
            status, cycles, count = self.kernel.layer_csg(op, a, b, r)
            if status:
                raise RuntimeError(f"layer_csg({name}) failed: {status}")
            step = {"name": name, "op": op, "a": a, "b": b, "r": r,
                    "cycles": cycles, "records": count}
            steps.append(step)
            self.stats["csg_cycles"] += cycles
        self.csg_steps = steps
        self._vox.clear()
        return steps

    def prune_layer(self, *, struct: int = S_FINAL,
                    seed_y: int | None = None,
                    coords=None, boundary: bool | None = None) -> dict:
        """Run the LNH BFS reachability pruning on one layer.

        ``coords=None`` prunes the whole structure (components can connect
        across chunks present in the layer); passing ``coords`` restricts the
        operation to that chunk.  Seeds are voxels with world ``y <= seed_y``
        (default ``prune_seed_y``), optionally plus voxels touching a chunk
        boundary (default ``prune_boundary``).
        """
        sy = self.prune_seed_y if seed_y is None else int(seed_y)
        bd = self.prune_boundary if boundary is None else bool(boundary)
        res = self.kernel.layer_prune(struct, seed_y=sy, coords=coords,
                                      boundary=bd)
        self.prune_stats = res
        self.stats["prune_cycles"] += int(res["cycles"])
        self.stats["pruned"] += int(res["pruned"])
        self.stats["kept"] += int(res["kept"])
        self.stats["prune_searches"] += int(res["searches"])
        self.stats["prune_inserts"] += int(res["inserts"])
        self._vox.clear()
        self._found.clear()
        return res

    # -- world-like interface (for plot.py / render.py) ---------------------
    def coords(self):
        return list(self._coords)

    def __len__(self):
        return len(self._coords)

    def __contains__(self, coords):
        return tuple(int(v) for v in coords) in self._chunks

    def get(self, coords):
        return self._chunks.get(tuple(int(v) for v in coords))

    def generate(self, coords, **_kw):
        coords = tuple(int(v) for v in coords)
        if coords not in self._chunks:
            self._chunks[coords] = LayerChunk(coords)
        return self._chunks[coords]

    def voxels(self, coords) -> np.ndarray:
        """Extract a composed 16^3 material array from LNH struct 6."""
        coords = tuple(int(v) for v in coords)
        vox = self._vox.get(coords)
        if vox is None:
            _status, found, vox = self.kernel.layer_extract(S_FINAL, *coords)
            self._vox[coords] = vox
            self._found[coords] = int(found)
        return vox

    def payload(self, coords) -> bytes:
        return np.ascontiguousarray(self.voxels(coords), dtype=np.uint8).tobytes()

    def layer_voxels(self, struct: int, coords) -> np.ndarray:
        """Extract one raw layer (before CSG) for inspection/tests."""
        _status, _found, vox = self.kernel.layer_extract(struct, *map(int, coords))
        return vox

    def lnh_cells(self) -> int:
        return int(self.kernel.layer_stats()[0])


def layered_region(kernel, tileset, *, mode: str = "primitives",
                   radius: int = 1, seed: int = 1,
                   field: str = "plateaus", field_args: dict | None = None,
                   use_wfc: bool | None = None,
                   use_canopy: bool | None = None, **kw) -> LayeredWorld:
    """Convenience: build a :class:`LayeredWorld` for a chunk cube."""
    lw = LayeredWorld(kernel, tileset, seed=seed, field=field,
                      field_args=field_args, mode=mode,
                      use_wfc=use_wfc, use_canopy=use_canopy, **kw)
    lw.generate_region(chunks_around((0, 0, 0), radius))
    return lw
