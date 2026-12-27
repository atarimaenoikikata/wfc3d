"""Infinite chunked world on top of the GPC WFC kernel.

Chunks are addressed by integer coordinates (cx, cy, cz); one chunk is 8x8x8
WFC cells = 16x16x16 voxels.  A chunk is a pure function of the world seed and
its coordinates, so generation is order independent and the world really is
infinite in all six directions.

Chunks that already have a generated neighbour are constrained by it, which
keeps the seams consistent; a density field keeps the overall shape (terrain,
caves, floating islands, ...).  Independently solved neighbours cannot match
every face exactly (see ``kernel/src/wfc.hxx``), so a shared plane may differ in
a voxel or two; ``World.seam_report`` measures that.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import canopy as cnp
from . import density as dn
from .tileset import Tileset

CH = 8                  # WFC cells per chunk side
NC = CH ** 3            # 512 cells
VOX = 2                 # voxels per cell side
CHUNK_VOX = CH * VOX    # 16 voxels per chunk side


def chunk_seed(world_seed: int, cx: int, cy: int, cz: int) -> int:
    """Deterministic 64-bit seed of one chunk (independent of generation order)."""
    h = hashlib.blake2b(digest_size=8)
    h.update(int(world_seed & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little"))
    for v in (cx, cy, cz):
        h.update(int(v).to_bytes(8, "little", signed=True))
    return int.from_bytes(h.digest(), "little")


@dataclass
class Chunk:
    coords: tuple[int, int, int]
    tiles: np.ndarray            # (512,) uint8 tile ids
    tolerance: int = 0           # worst seam tolerance the kernel had to use
    attempts: int = 1
    lookups: int = 0
    steps: int = 0
    vox: np.ndarray | None = None   # cached (16,16,16) materials
    canopy: np.ndarray | None = None  # optional packed 128-word canopy mask

    def __len__(self):
        return len(self.tiles)


class World:
    """Chunk store and generation policy around one GPC kernel."""

    def __init__(self, kernel, tileset: Tileset, *, seed: int = 1,
                 field: str = "uniform", field_args: dict | None = None,
                 max_chunks: int = 600, attempts: int = 4,
                 use_canopy: bool | None = None, canopy: bool | None = None,
                 biomes: bool = False):
        self.kernel = kernel
        self.tileset = tileset
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.field = field
        self.field_args = dict(field_args or {})
        self.biomes = bool(biomes)
        if use_canopy is None and canopy is not None:
            use_canopy = canopy
        if use_canopy is None:
            use_canopy = field == "canopy"
        self.use_canopy = bool(use_canopy)
        self.max_chunks = int(max_chunks)
        self.attempts = int(attempts)
        self._chunks: "OrderedDict[tuple[int,int,int], Chunk]" = OrderedDict()
        self._materials = tileset.tile_materials()      # (T, 8)
        self.stats = {"generated": 0, "reused": 0, "failed": 0, "evicted": 0,
                      "lookups": 0, "steps": 0, "relaxed": 0}

    # -- chunk access -------------------------------------------------------
    def __contains__(self, coords) -> bool:
        return tuple(int(v) for v in coords) in self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    def coords(self):
        return list(self._chunks)

    def get(self, coords) -> Chunk | None:
        return self._chunks.get(tuple(int(v) for v in coords))

    def _store(self, chunk: Chunk) -> Chunk:
        self._chunks[chunk.coords] = chunk
        self._chunks.move_to_end(chunk.coords)
        while len(self._chunks) > self.max_chunks:
            old, _gone = self._chunks.popitem(last=False)
            self.stats["evicted"] += 1
            try:
                self.kernel.delete_chunk(*old)
            except Exception:
                pass
        return chunk

    # -- generation ---------------------------------------------------------
    def density(self, coords) -> np.ndarray:
        """Target fill fraction of the 512 cells of ``coords``."""
        cx, cy, cz = (int(v) for v in coords)
        # Legacy stored worlds may still carry the old field name.
        field = "plateaus" if self.field == "canopy" else self.field
        vol = dn.field(field, cx, cy, cz, 1, 1, 1, seed=self.seed,
                       biomes=self.biomes, **self.field_args)
        return dn.chunk_density(vol, cx, cy, cz, origin=(cx, cy, cz))

    def generate(self, coords, *, refresh: bool = False) -> Chunk:
        """Generate one chunk on the GPC (or return the cached one)."""
        coords = tuple(int(c) for c in coords)
        if not refresh and coords in self._chunks:
            self._chunks.move_to_end(coords)
            self.stats["reused"] += 1
            return self._chunks[coords]

        result = self.kernel.generate_chunk(*coords, chunk_seed(self.seed, *coords),
                                            self.density(coords),
                                            attempts=self.attempts)
        self.stats["lookups"] += result.lookups
        self.stats["steps"] += result.steps
        if not result.ok:
            self.stats["failed"] += 1
            raise RuntimeError(f"WFC found no fill for chunk {coords}")
        if result.tolerance:
            self.stats["relaxed"] += 1
        self.stats["generated"] += 1
        overlay = None
        if self.use_canopy:
            fn = getattr(self.kernel, "canopy_mask", None)
            if fn is not None:
                overlay = fn(*coords, self.seed)
        return self._store(Chunk(coords, result.tiles, result.tolerance,
                                 result.attempts, result.lookups, result.steps,
                                 canopy=overlay))

    def generate_region(self, coords, *, progress=None) -> list[Chunk]:
        """Generate chunks in an order where each one has stored neighbours."""
        pending = {tuple(int(v) for v in c) for c in coords}
        total = len(pending)
        done: list[Chunk] = []
        while pending:
            best = min(pending, key=lambda c: (-self._neighbours(c), c))
            done.append(self.generate(best))
            pending.discard(best)
            if progress:
                progress(len(done), total)
        return done

    def _neighbours(self, coords) -> int:
        cx, cy, cz = coords
        return sum(1 for c in ((cx + 1, cy, cz), (cx - 1, cy, cz), (cx, cy + 1, cz),
                               (cx, cy - 1, cz), (cx, cy, cz + 1), (cx, cy, cz - 1))
                   if c in self._chunks)

    # -- derived data -------------------------------------------------------
    def _raw_voxels(self, coords) -> np.ndarray:
        """(16,16,16) material ids of one chunk, exactly as the GPC stored it."""
        chunk = self._chunks[tuple(int(v) for v in coords)]
        if chunk.vox is None:
            mats = self._materials[chunk.tiles]                  # (512, 8)
            vox = mats.reshape(CH, CH, CH, VOX, VOX, VOX) \
                      .transpose(0, 3, 1, 4, 2, 5) \
                      .reshape(CHUNK_VOX, CHUNK_VOX, CHUNK_VOX)
            if self.use_canopy:
                codes = (cnp.unpack_mask(chunk.canopy)
                         if chunk.canopy is not None
                         else cnp.compute_codes(*chunk.coords, self.seed))
                vox = cnp.apply_overlay(vox, codes)
            chunk.vox = vox
        return chunk.vox

    def voxels(self, coords) -> np.ndarray:
        """(16,16,16) material ids of one chunk, exactly as the GPC solved it."""
        return self._raw_voxels(tuple(int(v) for v in coords))

    def payload(self, coords) -> bytes:
        """4096 material bytes for the client-side renderer."""
        return np.ascontiguousarray(self.voxels(coords).reshape(-1)).tobytes()

    def seam_report(self, coords) -> dict:
        """Mismatching face voxels with the +axis neighbours (per axis).

        Chunks are solved independently, so a shared plane can differ in a
        voxel or two: this counts those voxels.  It is a structural limit of a
        64-tile domain (see ``kernel/src/wfc.hxx``), not an error, and it only
        ever shows up as a slightly discontinuous surface, never as a hole.
        """
        from .reference import check_seam
        coords = tuple(int(v) for v in coords)
        out = {}
        for axis in range(3):
            other = list(coords)
            other[axis] += 1
            other = tuple(other)
            if other in self._chunks:
                out[axis] = check_seam(self.tileset, self._chunks[coords].tiles,
                                       self._chunks[other].tiles, axis)
        return out

    def lnh_cells(self) -> int:
        cells, _tiles, _buckets = self.kernel.world_stats()
        return cells


def chunks_around(center, radius: int) -> list[tuple[int, int, int]]:
    """All chunk coordinates within a Chebyshev radius, nearest first."""
    cx, cy, cz = (int(v) for v in center)
    out = [(cx + dx, cy + dy, cz + dz)
           for dx in range(-radius, radius + 1)
           for dy in range(-radius, radius + 1)
           for dz in range(-radius, radius + 1)]
    out.sort(key=lambda c: (c[0] - cx) ** 2 + (c[1] - cy) ** 2 + (c[2] - cz) ** 2)
    return out
