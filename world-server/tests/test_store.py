import tempfile
import unittest
from pathlib import Path

import numpy as np

from world_server.chunks import tiles_to_voxels
from world_server.config import Config
from world_server.settings import apply_patch
from world_server.store import ChunkStore, StoreError
from tests.fakes import FakeTileset


class StoreTests(unittest.TestCase):
    def test_roundtrip_immutability_and_stats(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "world.sqlite3"
            ident = {"preset": "caves", "seed": 1}
            store = ChunkStore(path, ident)
            self.assertEqual(store.stats()["chunks"], 0)
            first = bytes(range(256)) * 2
            self.assertEqual(store.put_tiles((0, 0, 0), first, tolerance=2, attempts=3), first)
            # A second write must not overwrite the canonical chunk.
            second = bytes([7]) * 512
            self.assertEqual(store.put_tiles((0, 0, 0), second), first)
            self.assertEqual(store.get_tiles((0, 0, 0)), first)
            self.assertIsNone(store.get_tiles((1, 0, 0)))
            st = store.stats()
            self.assertEqual(st["chunks"], 1)
            self.assertEqual(st["payload_bytes"], 512)
            self.assertGreater(st["total_bytes"], 0)
            store.close()

            # Reopen: data and counters survive.
            store = ChunkStore(path, ident)
            self.assertEqual(store.get_tiles((0, 0, 0)), first)
            self.assertEqual(store.stats()["chunks"], 1)
            store.close()

            # A different world may not reuse the database.
            with self.assertRaises(StoreError):
                ChunkStore(path, {"preset": "caves", "seed": 2})

    def test_negative_and_many_coords(self):
        with tempfile.TemporaryDirectory() as td:
            store = ChunkStore(Path(td) / "w.sqlite3", {"seed": 1})
            for i in range(10):
                store.put_tiles((-3, i - 5, -100), bytes([i]) * 512)
            self.assertEqual(store.stats()["chunks"], 10)
            self.assertEqual(store.get_tiles((-3, -5, -100)), bytes([0]) * 512)
            store.close()

    def test_admin_password_must_differ_and_settings_validate(self):
        with self.assertRaises(ValueError):
            Config(password="same", admin_password="same")
        cfg = Config(password="user", admin_password="admin")
        new = apply_patch(cfg, {"seed": 5, "preset": "islands", "view_radius": 2})
        self.assertEqual((new.seed, new.preset, new.view_radius), (5, "islands", 2))
        self.assertEqual((new.password, new.admin_password), ("user", "admin"))
        for bad in ({"field": "nope"}, {"preset": "nope"}, {"seed": -1},
                    {"seed": True}, {"solidity": 2}, {"attempts": 0},
                    {"view_radius": 7}, {"memory_chunks": 0}, {"nope": 1}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                apply_patch(cfg, bad)

    def test_store_reset_clears_chunks_and_identity(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.sqlite3"
            store = ChunkStore(path, {"seed": 1})
            store.put_tiles((0, 0, 0), bytes([1]) * 512)
            store.reset({"seed": 2})
            self.assertEqual(store.stats()["chunks"], 0)
            self.assertIsNone(store.get_tiles((0, 0, 0)))
            store.put_tiles((0, 0, 0), bytes([2]) * 512)
            store.close()
            store = ChunkStore(path, {"seed": 2})
            self.assertEqual(store.get_tiles((0, 0, 0)), bytes([2]) * 512)
            store.close()
            with self.assertRaises(StoreError):
                ChunkStore(path, {"seed": 1})

    def test_tiles_to_voxels_layout(self):
        ids = (np.arange(512) % 3).astype(np.uint8)
        tiles = ids.tobytes()
        materials = FakeTileset().tile_materials()
        got = np.frombuffer(tiles_to_voxels(tiles, materials), dtype=np.uint8)
        expected = (materials[ids]
                    .reshape(8, 8, 8, 2, 2, 2)
                    .transpose(0, 3, 1, 4, 2, 5)
                    .reshape(-1))
        self.assertEqual(got.tobytes(), expected.tobytes())
        self.assertEqual(got.size, 4096)


if __name__ == "__main__":
    unittest.main()
