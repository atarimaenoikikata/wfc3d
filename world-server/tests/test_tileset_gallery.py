import unittest
from unittest import mock

import numpy as np

from world_server.tileset_gallery import (
    CHUNK_VOXELS, FINE_GALLERY_CHUNKS, MACRO_GALLERY_CHUNKS,
    TilesetGalleryGenerator, tile_origin,
)


class SmallTileset:
    palette = {0: (0, 0, 0), 1: (10, 20, 30)}
    env = {"drawDistance": 7}

    def __init__(self, materials):
        self._materials = np.asarray(materials, dtype=np.uint8)

    def tile_materials(self):
        return self._materials


class SmallMacroTileset:
    def __init__(self, materials):
        self._materials = np.asarray(materials, dtype=np.uint8)

    def tile_materials(self):
        return self._materials


def _voxel_index(x, y, z):
    cx, lx = divmod(x, 16)
    cy, ly = divmod(y, 16)
    cz, lz = divmod(z, 16)
    return cx, cy, cz, lx * 256 + ly * 16 + lz


def _material_at(generator, x, y, z):
    cx, cy, cz, idx = _voxel_index(x, y, z)
    payload, _meta = generator.generate((cx, cy, cz))
    return payload[idx]


def _assert_board(test, generator, mode, mats):
    for tile_index in range(len(mats)):
        x0, y0, z0 = tile_origin(mode, tile_index)
        tile_vox = 2 if mode == "fine" else 4
        for local_index in range(tile_vox ** 3):
            if mode == "fine":
                lx = (local_index >> 2) & 1
                ly = (local_index >> 1) & 1
                lz = local_index & 1
            else:
                lx = (local_index >> 4) & 3
                ly = (local_index >> 2) & 3
                lz = local_index & 3
            test.assertEqual(
                _material_at(generator, x0 + lx, y0 + ly, z0 + lz),
                int(mats[tile_index, local_index]))


class TilesetGalleryTests(unittest.TestCase):
    def _fine_tileset(self):
        mats = np.array([[10 + i for i in range(8)],
                         [20 + i for i in range(8)],
                         [30 + i for i in range(8)]], dtype=np.uint8)
        return SmallTileset(mats), mats

    def _macro_tileset(self):
        mats = np.array([[100 + i for i in range(64)],
                         [(200 + i) % 256 for i in range(64)],
                         [50 + i for i in range(64)]], dtype=np.uint8)
        return SmallMacroTileset(mats), mats

    def test_fine_gallery_layout_determinism_and_zero_chunks(self):
        tileset, mats = self._fine_tileset()
        macro_ts, macro_mats = self._macro_tileset()
        with mock.patch(
                "world_server.tileset_gallery.hier.learn_for_preset",
                return_value=(tileset, macro_ts)):
            gen = TilesetGalleryGenerator(tileset, mode="fine", preset="test")
        self.assertEqual(gen.mode, "fine")
        self.assertEqual(gen.format, "wfc-tileset")
        self.assertEqual(len(FINE_GALLERY_CHUNKS), 4)
        self.assertEqual(len(MACRO_GALLERY_CHUNKS), 9)
        # The two boards sit side-by-side with one empty chunk column between.
        self.assertEqual(
            sorted({cx for cx, _cy, _cz in FINE_GALLERY_CHUNKS}), [0, 1])
        self.assertEqual(
            sorted({cx for cx, _cy, _cz in MACRO_GALLERY_CHUNKS}), [3, 4, 5])
        self.assertNotIn((2, 0, 0), gen._gallery_chunks)
        # Every fine and macro tile is placed at its expected coordinate.
        for tile_index in range(len(mats)):
            row, col = divmod(tile_index, 8)
            self.assertEqual(tile_origin("fine", tile_index),
                             (1 + 4 * col, 6, 1 + 4 * row))
        for tile_index in range(len(macro_mats)):
            row, col = divmod(tile_index, 8)
            self.assertEqual(tile_origin("macro", tile_index),
                             (52 + 5 * col, 6, 4 + 5 * row))
        _assert_board(self, gen, "fine", mats)
        _assert_board(self, gen, "macro", macro_mats)
        # Gallery chunks are 4096-byte payloads; everything else is all-zero.
        for coords in (*FINE_GALLERY_CHUNKS, *MACRO_GALLERY_CHUNKS):
            payload, meta = gen.generate(coords)
            self.assertEqual(len(payload), CHUNK_VOXELS)
            self.assertEqual(meta["mode"], "fine")
            self.assertEqual(meta["format"], "wfc-tileset")
            self.assertEqual(meta["preset"], "test")
            self.assertEqual(meta["tiles"], 3)
            self.assertEqual(meta["attempts"], 1)
            self.assertEqual(meta["tolerance"], 0)
        for coords in ((2, 0, 0), (2, 0, 1), (-1, 0, 0), (6, 0, 0),
                       (0, 1, 0), (0, 0, 3), (100, -3, 200)):
            payload, meta = gen.generate(coords)
            self.assertEqual(payload, bytes(CHUNK_VOXELS))
            self.assertEqual(len(payload), CHUNK_VOXELS)
            self.assertEqual(meta["mode"], "fine")
        # Deterministic and stable across instances.
        with mock.patch(
                "world_server.tileset_gallery.hier.learn_for_preset",
                return_value=(tileset, macro_ts)):
            other = TilesetGalleryGenerator(
                tileset, mode="fine", preset="test")
        for coords in (*FINE_GALLERY_CHUNKS, *MACRO_GALLERY_CHUNKS):
            self.assertEqual(gen.generate(coords)[0], other.generate(coords)[0])
        self.assertEqual(gen.lnh_stats(), {
            "mode": "wfc-tileset", "format": "wfc-tileset",
            "gallery_mode": "fine", "tiles": 3, "chunks": 0,
            "limit": 2000, "cells": 0,
        })
        gen.set_lnh_limit(7)
        self.assertEqual(gen.lnh_stats()["limit"], 7)
        gen.close()

    def test_macro_gallery_layout_and_reconfigure(self):
        fine_ts, _fine_mats = self._fine_tileset()
        macro_ts, macro_mats = self._macro_tileset()
        with mock.patch(
                "world_server.tileset_gallery.hier.from_fine_tileset",
                return_value=macro_ts) as build_macro:
            gen = TilesetGalleryGenerator(fine_ts, mode="fine", preset=None)
            build_macro.assert_called_once_with(fine_ts)
        with mock.patch(
                "world_server.tileset_gallery.hier.from_fine_tileset",
                return_value=macro_ts) as build_macro:
            gen.reconfigure(
                fine_ts, seed=1, field="uniform", field_args={},
                attempts=4, lnh_chunks=10, mode="macro", csg_preset=None,
                format="wfc-tileset", preset=None)
            build_macro.assert_called_once_with(fine_ts)
        self.assertEqual(gen.mode, "macro")
        self.assertEqual(len(MACRO_GALLERY_CHUNKS), 9)
        for tile_index in range(len(macro_mats)):
            row, col = divmod(tile_index, 8)
            self.assertEqual(tile_origin("macro", tile_index),
                             (52 + 5 * col, 6, 4 + 5 * row))
        _assert_board(self, gen, "macro", macro_mats)
        for coords in MACRO_GALLERY_CHUNKS:
            payload, meta = gen.generate(coords)
            self.assertEqual(len(payload), CHUNK_VOXELS)
            self.assertEqual(meta["mode"], "macro")
            self.assertEqual(meta["tiles"], 3)
        # Non-gallery chunks (including the separator column) are zero.
        for coords in ((2, 0, 0), (-1, 0, 0), (6, 0, 0), (0, 1, 0),
                       (5, 0, 3)):
            payload, _meta = gen.generate(coords)
            self.assertEqual(payload, bytes(CHUNK_VOXELS))
        self.assertEqual(gen.lnh_stats()["gallery_mode"], "macro")
        self.assertEqual(gen.lnh_stats()["limit"], 10)
        # Back to fine, then preset-selected macro uses learn_for_preset.
        with mock.patch(
                "world_server.tileset_gallery.hier.from_fine_tileset",
                return_value=macro_ts):
            gen.reconfigure(
                fine_ts, seed=1, field="uniform", field_args={},
                attempts=4, lnh_chunks=10, mode="fine", csg_preset=None,
                format="wfc-tileset", preset=None, canopy=True, biomes=True)
        self.assertFalse(gen.canopy)
        self.assertFalse(gen.biomes)
        self.assertEqual(gen.mode, "fine")
        self.assertEqual(gen.lnh_stats()["gallery_mode"], "fine")
        with mock.patch(
                "world_server.tileset_gallery.hier.learn_for_preset",
                return_value=(fine_ts, macro_ts)) as learn:
            gen.reconfigure(
                fine_ts, seed=1, field="uniform", field_args={},
                attempts=4, lnh_chunks=10, mode="macro", csg_preset=None,
                format="wfc-tileset", preset="caves")
            learn.assert_called_once_with("caves")
        self.assertEqual(gen.preset, "caves")
        self.assertEqual(gen.mode, "macro")
        payload, meta = gen.generate((0, 0, 0))
        self.assertEqual(len(payload), CHUNK_VOXELS)
        self.assertEqual(meta["preset"], "caves")

    def test_invalid_modes_and_format(self):
        tileset, _ = self._fine_tileset()
        macro_ts, _ = self._macro_tileset()
        with mock.patch(
                "world_server.tileset_gallery.hier.from_fine_tileset",
                return_value=macro_ts):
            with self.assertRaises(ValueError):
                TilesetGalleryGenerator(tileset, mode="wfc")
            with self.assertRaises(ValueError):
                TilesetGalleryGenerator(tileset, format="chunks")
            gen = TilesetGalleryGenerator(tileset, mode="fine")
            with self.assertRaises(ValueError):
                gen.reconfigure(
                    tileset, seed=0, field="uniform", field_args={},
                    attempts=1, lnh_chunks=10, mode="nope",
                    csg_preset=None, format="wfc-tileset", preset=None)
            with self.assertRaises(ValueError):
                gen.reconfigure(
                    tileset, seed=0, field="uniform", field_args={},
                    attempts=1, lnh_chunks=10, mode="fine",
                    csg_preset=None, format="chunks", preset=None)


if __name__ == "__main__":
    unittest.main()
