"""Sparse LNH voxel layers, hardware CSG and LNH-only ablation modes.

The WFC solver still runs on the RISC-V core and stores chunk domains in LNH
structure 1.  This module adds a second, sparse representation:

  struct 2  BASE    solid voxels (key -> material)
  struct 3  TOP     top-facing grass shell
  struct 4  CARVE   erosion / tunnel mask
  struct 5  DETAIL  canopy / vines / moss
  struct 6  FINAL   composed result (also used as CSG scratch)
  struct 7  SCRATCH CSG scratch

A voxel key is chunk-major with a vertical-contiguous local index:

  [ cx(16) | cy(16) | cz(16) | lx(4) | lz(4) | ly(4) ]

so one 16^3 chunk is the contiguous range ``[base, base + 0xFFF]`` and the
value is the material id.  Composition uses the hardware key-set operations
``lnh_and_sync`` / ``lnh_or_sync`` / ``lnh_not_sync``; extraction uses ordered
``lnh_nsm`` traversal.

Modes:
  ``hybrid``     WFC chunks (and optionally canopy) materialised into layers,
                 then composed by hardware CSG.  With grove + canopy this is
                 bit-identical to the existing world.
  ``primitives`` no WFC and no canopy: tiny integer spheres/slab/tunnels are
                 emitted on the GPC and composed by LNH.  This isolates what
                 LNH itself contributes.
  ``external``   the host uploads arbitrary (16,16,16) material arrays into
                 layers; the kernel only stores/composes/extracts them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .world import CHUNK_VOX, World, chunks_around
from .samples import STONE, GRASS, MOSS, BARK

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

LAYER_NAMES = {
    S_WFC: "wfc",
    S_BASE: "base",
    S_TOP: "top",
    S_CARVE: "carve",
    S_DETAIL: "detail",
    S_FINAL: "final",
    S_SCRATCH: "scratch",
}


@dataclass
class LayerChunk:
    coords: tuple[int, int, int]


class LayeredWorld:
    """A sparse LNH layer world with hardware CSG composition."""

    def __init__(self, kernel, tileset, *, seed: int = 1,
                 field: str = "canopy", field_args: dict | None = None,
                 mode: str = "hybrid", use_wfc: bool | None = None,
                 use_canopy: bool | None = None, max_chunks: int = 10000,
                 attempts: int = 4):
        if mode not in ("hybrid", "primitives", "external"):
            raise ValueError(f"unknown mode {mode!r}")
        self.kernel = kernel
        self.tileset = tileset
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.field = field
        self.field_args = dict(field_args or {})
        self.mode = mode
        if mode == "hybrid":
            self.use_wfc = True if use_wfc is None else bool(use_wfc)
            self.use_canopy = (field == "canopy") if use_canopy is None else bool(use_canopy)
            if not self.use_wfc and not self.use_canopy:
                raise ValueError("hybrid mode needs WFC and/or canopy enabled")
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
        self.emit_counts: dict[str, int] = {}
        self.stats = {"generated": 0, "reused": 0, "evicted": 0,
                      "lookups": 0, "steps": 0, "csg_cycles": 0,
                      "emit_records": 0}

    # -- lifecycle ----------------------------------------------------------
    def clear(self) -> None:
        self.kernel.layer_clear(0)
        self._coords = []
        self._vox.clear()
        self._found.clear()
        self._chunks.clear()
        self.csg_steps = []
        self.emit_counts = {}
        self.stats.update({"generated": 0, "reused": 0, "evicted": 0,
                           "lookups": 0, "steps": 0, "csg_cycles": 0,
                           "emit_records": 0})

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
                world = World(self.kernel, self.tileset, seed=self.seed,
                              field=self.field, field_args=self.field_args,
                              max_chunks=self.max_chunks, attempts=self.attempts)
                world.generate_region(coords, progress=progress)
                self.wfc_world = world
                self.stats["lookups"] += world.stats.get("lookups", 0)
                self.stats["steps"] += world.stats.get("steps", 0)
                n = 0
                for c in coords:
                    status, count = self.kernel.layer_emit_wfc(*c)
                    if status:
                        raise RuntimeError(f"layer_emit_wfc failed: {status}")
                    n += count
                    if progress:
                        progress(0, 1)
                self.emit_counts["wfc"] = n
            if self.use_canopy:
                n = 0
                for c in coords:
                    status, count = self.kernel.layer_emit_canopy(*c, self.seed)
                    if status:
                        raise RuntimeError(f"layer_emit_canopy failed: {status}")
                    n += count
                self.emit_counts["canopy"] = n
        elif self.mode == "primitives":
            totals = [0, 0, 0, 0]
            for c in coords:
                status, b, t, ca, d = self.kernel.layer_emit_primitives(*c, self.seed)
                if status:
                    raise RuntimeError(f"layer_emit_primitives failed: {status}")
                for i, v in enumerate((b, t, ca, d)):
                    totals[i] += v
            self.emit_counts = dict(zip(("base", "top", "carve", "detail"), totals))
        else:  # external: layers are expected to be loaded before compose()
            pass

        self.stats["emit_records"] = int(sum(self.emit_counts.values()))
        self.compose()
        self._chunks = {c: LayerChunk(c) for c in coords}
        self.stats["generated"] = len(coords)
        return [self._chunks[c] for c in coords]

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
            ("top_over_base", OP_OR, S_TOP, S_BASE, S_SCRATCH),
            ("carve", OP_NOT, S_SCRATCH, S_CARVE, S_FINAL),
            ("add_detail", OP_OR, S_FINAL, S_DETAIL, S_SCRATCH),
        )
        for name, op, a, b, r in plan:
            status, cycles, count = self.kernel.layer_csg(op, a, b, r)
            if status:
                raise RuntimeError(f"layer_csg({name}) failed: {status}")
            step = {"name": name, "op": op, "a": a, "b": b, "r": r,
                    "cycles": cycles, "records": count}
            steps.append(step)
            self.stats["csg_cycles"] += cycles
        # Set-operation trees traverse via get_first/next but their search
        # index can be incomplete; rebuild the composed world with ordinary
        # inserts so ordered chunk extraction is reliable.
        status, cycles, count = self.kernel.layer_rebuild(S_SCRATCH, S_FINAL)
        if status:
            raise RuntimeError(f"layer_rebuild failed: {status}")
        steps.append({"name": "normalize", "op": -1, "a": S_SCRATCH,
                      "b": 0, "r": S_FINAL, "cycles": cycles, "records": count})
        self.stats["csg_cycles"] += cycles
        self.csg_steps = steps
        self._vox.clear()
        return steps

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
                   field: str = "canopy", field_args: dict | None = None,
                   use_wfc: bool | None = None,
                   use_canopy: bool | None = None, **kw) -> LayeredWorld:
    """Convenience: build a :class:`LayeredWorld` for a chunk cube."""
    lw = LayeredWorld(kernel, tileset, seed=seed, field=field,
                      field_args=field_args, mode=mode,
                      use_wfc=use_wfc, use_canopy=use_canopy, **kw)
    lw.generate_region(chunks_around((0, 0, 0), radius))
    return lw
