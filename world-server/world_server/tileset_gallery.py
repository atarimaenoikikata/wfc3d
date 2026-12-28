"""CPU-only floating WFC tileset gallery generator.

The ``wfc-tileset`` world format shows a preset's fine and macro tilesets
together as two readable 8x8 boards floating side-by-side in empty air.  It
never touches the GPC or loads a kernel image: gallery chunk payloads are
precomputed from the tilesets when the tileset/mode changes and every
non-gallery chunk is an all-zero 4096-byte voxel payload.

Layout (row-major: tile ``i`` at row ``i // 8`` along Z, column ``i % 8``
along X):

* ``fine``: 2x2x2 tiles with pitch 4 (2-voxel gap), starting at
  ``x = 1 + 4*col``, ``z = 1 + 4*row``, ``y = 6`` (tiles occupy ``y=6..7``).
  The board spans chunks ``(cx, 0, cz)`` for ``cx, cz`` in ``0..1`` (2x2).
* one empty chunk column (``cx = 2``) separates the two boards.
* ``macro``: 4x4x4 hierarchical macro tiles with pitch 5 (1-voxel gap),
  starting at ``x = 52 + 5*col``, ``z = 4 + 5*row``, ``y = 6`` (tiles occupy
  ``y=6..9``).  The board spans chunks ``(cx, 0, cz)`` for ``cx`` in ``3..5``
  and ``cz`` in ``0..2`` (3x3).

Fine tile materials are indexed by ``lx*4 + ly*2 + lz``; macro tile materials
are indexed by ``lx*16 + ly*4 + lz`` (``MACRO_VOXEL_XYZ`` in
``wfc3d.hierarchical``).  Chunk payloads are 16^3 uint8 material bytes in
``x*256 + y*16 + z`` order.
"""
from __future__ import annotations

import numpy as np

from wfc3d import hierarchical as hier

from .config import TILESET_GALLERY_MODES, TILESET_GALLERY_VERSION

CHUNK_VOX = 16
CHUNK_VOXELS = CHUNK_VOX ** 3
ZERO_PAYLOAD = bytes(CHUNK_VOXELS)

BOARD_SIZE = 8
FINE_TILE_VOX = 2
FINE_PITCH = 4
FINE_ORIGIN = (1, 6, 1)
FINE_GALLERY_CHUNKS = tuple(
    (cx, 0, cz) for cx in range(2) for cz in range(2))

MACRO_TILE_VOX = 4
MACRO_PITCH = 5
# The fine board occupies chunk columns 0..1; leave chunk column 2 empty so
# the macro board (columns 3..5) sits side-by-side with a full chunk gap.
MACRO_CHUNK_X_OFFSET = 3
MACRO_ORIGIN = (4 + MACRO_CHUNK_X_OFFSET * CHUNK_VOX, 6, 4)
MACRO_GALLERY_CHUNKS = tuple(
    (MACRO_CHUNK_X_OFFSET + cx, 0, cz)
    for cx in range(3) for cz in range(3))


def tile_origin(mode: str, index: int) -> tuple[int, int, int]:
    """World-space minimum voxel ``(x, y, z)`` of board tile ``index``."""
    row, col = divmod(int(index), BOARD_SIZE)
    if mode == "fine":
        ox, oy, oz = FINE_ORIGIN
        pitch = FINE_PITCH
    elif mode == "macro":
        ox, oy, oz = MACRO_ORIGIN
        pitch = MACRO_PITCH
    else:
        raise ValueError("mode must be one of: " + ", ".join(TILESET_GALLERY_MODES))
    return ox + pitch * col, oy, oz + pitch * row


def _gallery_chunks(tileset, *, mode: str) -> dict[tuple[int, int, int], bytes]:
    mats = np.asarray(tileset.tile_materials(), dtype=np.uint8)
    tile_vox = FINE_TILE_VOX if mode == "fine" else MACRO_TILE_VOX
    voxels_per_tile = tile_vox ** 3
    if mats.ndim != 2 or mats.shape[1] != voxels_per_tile:
        raise ValueError(
            f"{mode} tileset materials must have shape (n, {voxels_per_tile})")
    coords = (FINE_GALLERY_CHUNKS if mode == "fine"
              else MACRO_GALLERY_CHUNKS)
    buffers = {coords_: bytearray(CHUNK_VOXELS) for coords_ in coords}
    for tile_index in range(min(int(mats.shape[0]), BOARD_SIZE * BOARD_SIZE)):
        x0, y0, z0 = tile_origin(mode, tile_index)
        for local_index in range(voxels_per_tile):
            if mode == "fine":
                lx = (local_index >> 2) & 1
                ly = (local_index >> 1) & 1
                lz = local_index & 1
            else:
                lx = (local_index >> 4) & 3
                ly = (local_index >> 2) & 3
                lz = local_index & 3
            wx, wy, wz = x0 + lx, y0 + ly, z0 + lz
            cx, vx = divmod(wx, CHUNK_VOX)
            cy, vy = divmod(wy, CHUNK_VOX)
            cz, vz = divmod(wz, CHUNK_VOX)
            key = (cx, cy, cz)
            buf = buffers.get(key)
            if buf is None:
                continue
            buf[vx * 256 + vy * 16 + vz] = int(mats[tile_index, local_index])
    return {key: bytes(buf) for key, buf in buffers.items()}


def fine_gallery_chunks(tileset) -> dict[tuple[int, int, int], bytes]:
    return _gallery_chunks(tileset, mode="fine")


def macro_gallery_chunks(tileset) -> dict[tuple[int, int, int], bytes]:
    return _gallery_chunks(tileset, mode="macro")


class TilesetGalleryGenerator:
    """Generator interface for the ``wfc-tileset`` format (no GPC/kernel)."""

    FORMATS = ("wfc-tileset",)

    def __init__(self, tileset, *, seed: int = 0, field: str = "uniform",
                 field_args: dict | None = None, attempts: int = 1,
                 lnh_chunks: int = 2000, mode: str = "fine",
                 csg_preset: str | None = None, format: str = "wfc-tileset",
                 preset: str | None = None, canopy: bool = False,
                 biomes: bool = False):
        if format != "wfc-tileset":
            raise ValueError("TilesetGalleryGenerator only supports format "
                             "'wfc-tileset'")
        if mode not in TILESET_GALLERY_MODES:
            raise ValueError("mode must be one of: " +
                             ", ".join(TILESET_GALLERY_MODES))
        self._macro_cache: dict[str, object] = {}
        self._setup(
            tileset, seed=seed, field=field, field_args=field_args,
            attempts=attempts, lnh_chunks=lnh_chunks, mode=mode,
            csg_preset=csg_preset, format=format, preset=preset,
            canopy=canopy, biomes=biomes,
        )

    def _setup(self, tileset, *, seed: int, field: str,
               field_args: dict | None, attempts: int, lnh_chunks: int,
               mode: str, csg_preset: str | None, format: str,
               preset: str | None, canopy: bool = False,
               biomes: bool = False) -> None:
        if format != "wfc-tileset":
            raise ValueError("TilesetGalleryGenerator only supports format "
                             "'wfc-tileset'")
        if mode not in TILESET_GALLERY_MODES:
            raise ValueError("mode must be one of: " +
                             ", ".join(TILESET_GALLERY_MODES))
        self.format = format
        self.preset = None if preset is None else str(preset)
        self.tileset = tileset
        self.seed = int(seed)
        self.field = field
        self.field_args = dict(field_args or {})
        self.solidity = float(self.field_args.get("solidity", 0.30))
        self.attempts = int(attempts)
        self.lnh_limit = max(1, int(lnh_chunks))
        self.mode = mode
        # The gallery ignores the canopy overlay and biomes; keep the shared
        # generator attributes normalised to off like other non-WFC modes.
        self.canopy = False
        self.biomes = False
        # CSG presets do not apply to the gallery; keep the shared settings
        # shape with the same hidden default as other preset-less modes.
        self.csg_preset = "garden" if csg_preset is None else str(csg_preset)
        self.world = None
        self.layers = None
        if self.preset is not None:
            macro_ts = self._macro_cache.get(self.preset)
            if macro_ts is None:
                _fine_ts, macro_ts = hier.learn_for_preset(self.preset)
                self._macro_cache[self.preset] = macro_ts
        else:
            macro_ts = hier.from_fine_tileset(tileset)
        self.macro_tileset = macro_ts
        self._fine_chunks = fine_gallery_chunks(tileset)
        self._macro_chunks = macro_gallery_chunks(macro_ts)
        self._gallery_chunks = {**self._fine_chunks, **self._macro_chunks}
        # Keep reporting the selected mode's tile count for compatibility;
        # both boards are always present in the gallery.
        gallery_tileset = macro_ts if mode == "macro" else tileset
        mats = np.asarray(gallery_tileset.tile_materials())
        self._tile_count = int(mats.shape[0])
        self._last_layer_meta = {}

    def reconfigure(self, tileset, *, seed: int, field: str,
                    field_args: dict, attempts: int, lnh_chunks: int,
                    mode: str = "fine", csg_preset: str | None = None,
                    format: str = "wfc-tileset",
                    preset: str | None = None, canopy: bool = False,
                    biomes: bool = False) -> None:
        self._setup(
            tileset, seed=seed, field=field, field_args=field_args,
            attempts=attempts, lnh_chunks=lnh_chunks, mode=mode,
            csg_preset=csg_preset, format=format, preset=preset,
            canopy=canopy, biomes=biomes,
        )

    def generate(self, coords) -> tuple[bytes, dict]:
        coords = tuple(int(c) for c in coords)
        payload = self._gallery_chunks.get(coords, ZERO_PAYLOAD)
        meta = {
            "mode": self.mode,
            "format": "wfc-tileset",
            "preset": self.preset,
            "tiles": self._tile_count,
            "tolerance": 0,
            "attempts": 1,
            "gallery_version": TILESET_GALLERY_VERSION,
        }
        self._last_layer_meta = dict(meta)
        return payload, meta

    def set_lnh_limit(self, lnh_chunks: int) -> None:
        self.lnh_limit = max(1, int(lnh_chunks))

    def lnh_stats(self) -> dict:
        return {
            "mode": "wfc-tileset",
            "format": "wfc-tileset",
            "gallery_mode": self.mode,
            "tiles": self._tile_count,
            "chunks": 0,
            "limit": self.lnh_limit,
            "cells": 0,
        }

    def close(self) -> None:
        pass
