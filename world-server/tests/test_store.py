import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from world_server.chunks import tiles_to_voxels
from world_server.config import (
    CSG_GEOMETRY_VERSION, Config, resolve_world_settings,
)
from world_server.settings import apply_patch
from world_server.store import ChunkStore, MemoryStore, StoreError, read_world_meta
from world_server.view import chunks_in_view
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
            # Batched reads (more than one SQL parameter batch).
            for i in range(260):
                store.put_tiles((i, 1, 1), bytes([i % 256]) * 512)
            coords = [(-3, -5, -100), (0, 1, 1), (259, 1, 1), (999, 0, 0)]
            got = store.get_tiles_many(coords)
            self.assertEqual(set(got), {(-3, -5, -100), (0, 1, 1), (259, 1, 1)})
            self.assertEqual(got[(259, 1, 1)], bytes([259 % 256]) * 512)
            store.close()

    def test_stats_snapshot_does_not_block_on_writer_lock(self):
        with tempfile.TemporaryDirectory() as td:
            store = ChunkStore(Path(td) / "w.sqlite3", {"seed": 1})
            store.put_tiles((0, 0, 0), bytes([1]) * 512)
            holding = threading.Event()
            release = threading.Event()

            def hold_lock():
                with store._lock:
                    holding.set()
                    release.wait(2.0)

            worker = threading.Thread(target=hold_lock)
            worker.start()
            self.assertTrue(holding.wait(1.0))
            try:
                t0 = time.perf_counter()
                stats = store.stats()
                elapsed = time.perf_counter() - t0
            finally:
                release.set()
                worker.join(2.0)
            self.assertLess(elapsed, 0.05)
            self.assertEqual(stats["chunks"], 1)
            store.close()

    def test_admin_password_must_differ_and_settings_validate(self):
        with self.assertRaises(ValueError):
            Config(password="same", admin_password="same")
        defaults = Config(password="user", admin_password="admin")
        self.assertEqual((defaults.preset, defaults.mode,
                          defaults.csg_preset, defaults.ephemeral),
                         ("grove", "primitives", "spires", True))
        cfg = Config(password="user", admin_password="admin",
                     preset="caves", mode="wfc")
        self.assertEqual(cfg.csg_preset, "garden")
        self.assertEqual(Config(password="user", mode="pruned").csg_preset,
                         "lattice")
        with self.assertRaises(ValueError):
            Config(password="user", mode="pruned", csg_preset="garden")
        with self.assertRaises(ValueError):
            Config(password="user", mode="primitives", csg_preset="lattice")
        new = apply_patch(cfg, {"seed": 5, "preset": "islands",
                                "view_radius": 1.5, "view_height": 0.5})
        self.assertEqual((new.seed, new.preset, new.view_radius, new.view_height),
                         (5, "islands", 1.5, 0.5))
        self.assertEqual((new.password, new.admin_password), ("user", "admin"))
        for bad in ({"field": "nope"}, {"field": "canopy"},
                    {"canopy": 1}, {"canopy": "yes"},
                    {"biomes": 1}, {"biomes": "yes"},
                    {"preset": "nope"}, {"mode": "nope"},
                    {"mode": 1}, {"csg_preset": "nope"}, {"csg_preset": 1},
                    {"seed": -1},
                    {"seed": True}, {"solidity": 2}, {"attempts": 0},
                    {"view_radius": 13}, {"view_radius": -0.1},
                    {"view_radius": True}, {"view_radius": float("nan")},
                    {"view_height": 13}, {"view_height": -0.1},
                    {"view_height": True}, {"view_height": float("nan")},
                    {"memory_chunks": 0}, {"nope": 1}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                apply_patch(cfg, bad)
        big_view = apply_patch(cfg, {"view_radius": 12, "view_height": 12})
        self.assertEqual((big_view.view_radius, big_view.view_height), (12.0, 12.0))
        new_mode = apply_patch(cfg, {"mode": "primitives"})
        self.assertEqual(new_mode.mode, "primitives")
        self.assertEqual(new_mode.world_identity()["mode"], "primitives")
        self.assertEqual(new_mode.world_identity()["csg_version"],
                         CSG_GEOMETRY_VERSION)
        pruned = apply_patch(cfg, {"mode": "pruned"})
        self.assertEqual(pruned.mode, "pruned")
        self.assertEqual(pruned.csg_preset, "lattice")
        self.assertEqual(pruned.world_identity()["mode"], "pruned")
        self.assertEqual(pruned.world_identity()["csg_version"],
                         CSG_GEOMETRY_VERSION)
        self.assertNotIn("csg_preset", pruned.world_identity())
        spires = apply_patch(cfg, {"mode": "primitives", "csg_preset": "spires"})
        self.assertEqual(spires.csg_preset, "spires")
        self.assertEqual(spires.world_identity()["csg_preset"], "spires")
        # Every CSG preset is now seeded geometry, so all layer-mode
        # identities carry the geometry version.
        self.assertEqual(spires.world_identity()["csg_version"],
                         CSG_GEOMETRY_VERSION)
        roots = apply_patch(cfg, {"mode": "pruned", "csg_preset": "roots"})
        self.assertEqual(roots.csg_preset, "roots")
        self.assertEqual(roots.world_identity()["csg_preset"], "roots")
        self.assertEqual(roots.world_identity()["csg_version"],
                         CSG_GEOMETRY_VERSION)
        # Mode-specific preset validation: primitives/pruned lists are disjoint.
        for bad in ({"mode": "pruned", "csg_preset": "garden"},
                    {"mode": "primitives", "csg_preset": "lattice"},
                    {"mode": "pruned", "csg_preset": "spires"},
                    {"mode": "primitives", "csg_preset": "roots"}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                apply_patch(cfg, bad)
        default_layer = apply_patch(cfg, {"mode": "primitives"})
        self.assertEqual(default_layer.csg_preset, "garden")
        self.assertNotIn("csg_preset", default_layer.world_identity())
        # csg_preset is irrelevant to WFC identity.
        self.assertNotIn("csg_preset",
                         apply_patch(cfg, {"csg_preset": "spires"}).world_identity())
        # Default WFC/hybrid identities stay compatible with older databases.
        self.assertNotIn("mode", cfg.world_identity())
        self.assertNotIn("csg_version", cfg.world_identity())
        self.assertNotIn("canopy", cfg.world_identity())
        hybrid = apply_patch(cfg, {"mode": "hybrid"})
        self.assertNotIn("csg_version", hybrid.world_identity())
        # Canopy is an independent generation option for WFC/hybrid modes.
        canopy = apply_patch(cfg, {"canopy": True, "field": "plateaus"})
        self.assertTrue(canopy.canopy)
        self.assertEqual(canopy.world_identity()["canopy"], True)
        self.assertEqual(canopy.world_identity()["field"], "plateaus")
        self.assertNotEqual(canopy.world_identity(), cfg.world_identity())
        self.assertEqual(
            apply_patch(cfg, {"canopy": True}).world_identity()["canopy"], True)
        self.assertEqual(
            apply_patch(cfg, {"mode": "primitives",
                              "canopy": True}).world_identity()["canopy"],
            True)
        self.assertEqual(
            apply_patch(cfg, {"mode": "pruned",
                              "canopy": True}).world_identity()["canopy"],
            True)

    def test_biomes_identity_settings_and_resolution(self):
        from world_server.config import (
            HIER_VERSION, mode_uses_biomes, world_identity_for,
        )
        self.assertTrue(mode_uses_biomes("chunks", "wfc"))
        self.assertTrue(mode_uses_biomes("chunks", "hybrid"))
        self.assertFalse(mode_uses_biomes("chunks", "primitives"))
        self.assertFalse(mode_uses_biomes("chunks", "pruned"))
        self.assertTrue(mode_uses_biomes("morton", "hierarchical"))
        self.assertFalse(mode_uses_biomes("morton", "fields"))
        self.assertFalse(mode_uses_biomes("morton", "csg"))
        self.assertFalse(mode_uses_biomes("wfc-tileset", "fine"))
        self.assertFalse(mode_uses_biomes("wfc-tileset", "macro"))
        # Non-boolean values are rejected by Config and apply_patch.
        for bad in (1, "yes"):
            with self.assertRaises(ValueError):
                Config(password="u", mode="wfc", biomes=bad)
            with self.assertRaises(ValueError):
                apply_patch(Config(password="u", mode="wfc"), {"biomes": bad})
        defaults = Config(password="u")
        self.assertFalse(defaults.biomes)
        self.assertIs(defaults.public_world()["biomes"], False)
        self.assertIn("biomes", defaults.persisted_settings())
        # chunks wfc/hybrid: enabled biomes add the identity key, disabled/absent
        # keeps the legacy identity.
        wfc = Config(password="u", mode="wfc")
        self.assertNotIn("biomes", wfc.world_identity())
        wfc_biomes = Config(password="u", mode="wfc", biomes=True)
        self.assertTrue(wfc_biomes.biomes)
        self.assertEqual(wfc_biomes.world_identity()["biomes"], True)
        self.assertNotEqual(wfc_biomes.world_identity(), wfc.world_identity())
        hybrid = Config(password="u", mode="hybrid")
        self.assertNotIn("biomes", hybrid.world_identity())
        hybrid_biomes = Config(password="u", mode="hybrid", biomes=True)
        self.assertEqual(hybrid_biomes.world_identity()["biomes"], True)
        self.assertEqual(hybrid_biomes.world_identity()["mode"], "hybrid")
        self.assertNotIn("biomes",
                         apply_patch(hybrid_biomes,
                                     {"biomes": False}).world_identity())
        # primitives/pruned normalize biomes to False and omit it from identity.
        for mode in ("primitives", "pruned"):
            cfg = Config(password="u", mode=mode, biomes=True)
            self.assertFalse(cfg.biomes)
            self.assertNotIn("biomes", cfg.world_identity())
        self.assertFalse(
            apply_patch(wfc_biomes, {"mode": "primitives"}).biomes)
        self.assertNotIn(
            "biomes",
            apply_patch(wfc_biomes, {"mode": "pruned"}).world_identity())
        switched = apply_patch(wfc_biomes, {"mode": "primitives"})
        self.assertFalse(apply_patch(switched, {"mode": "wfc"}).biomes)
        # morton hierarchical honors biomes; fields/csg normalize it away.
        hier = Config(password="u", format="morton", mode="hierarchical")
        self.assertFalse(hier.biomes)
        self.assertNotIn("biomes", hier.world_identity())
        hier_biomes = Config(password="u", format="morton",
                             mode="hierarchical", biomes=True)
        self.assertTrue(hier_biomes.biomes)
        self.assertEqual(hier_biomes.world_identity()["biomes"], True)
        self.assertEqual(hier_biomes.world_identity()["hier_version"],
                         HIER_VERSION)
        self.assertEqual(
            world_identity_for({"format": "morton", "preset": "caves",
                                "field": "terrain", "mode": "hierarchical",
                                "seed": 1, "solidity": 0.3, "attempts": 4,
                                "biomes": True})["biomes"],
            True)
        self.assertNotIn(
            "biomes",
            world_identity_for({"format": "morton", "preset": "caves",
                                "field": "terrain", "mode": "hierarchical",
                                "seed": 1, "solidity": 0.3, "attempts": 4,
                                "biomes": False}))
        for mode in ("fields", "csg"):
            cfg = Config(password="u", format="morton", mode=mode, biomes=True)
            self.assertFalse(cfg.biomes)
            self.assertNotIn("biomes", cfg.world_identity())
            patched = apply_patch(
                Config(password="u", format="morton", mode=mode),
                {"biomes": True})
            self.assertFalse(patched.biomes)
            self.assertNotIn("biomes", patched.world_identity())
            self.assertNotIn(
                "biomes",
                world_identity_for({"format": "morton", "preset": "caves",
                                    "mode": mode, "seed": 1, "solidity": 0.3,
                                    "biomes": True}))
        # wfc-tileset ignores and normalizes biomes.
        gallery = Config(password="u", format="wfc-tileset", biomes=True)
        self.assertFalse(gallery.biomes)
        self.assertNotIn("biomes", gallery.world_identity())
        self.assertEqual(
            world_identity_for({"format": "wfc-tileset", "preset": "caves",
                                "mode": "fine", "biomes": True}),
            world_identity_for({"format": "wfc-tileset", "preset": "caves",
                                "mode": "fine"}))
        patched_gallery = apply_patch(
            Config(password="u", format="wfc-tileset"), {"biomes": True})
        self.assertFalse(patched_gallery.biomes)
        # CLI resolution: fresh worlds apply biomes only to applicable modes.
        empty_cli = {k: None for k in
                     ("format", "preset", "field", "canopy", "biomes", "mode",
                      "seed", "solidity", "attempts", "csg_preset",
                      "view_radius", "view_height", "memory_chunks",
                      "lnh_chunks")}
        self.assertTrue(resolve_world_settings(
            {**empty_cli, "mode": "wfc", "biomes": True}, None)["biomes"])
        self.assertTrue(resolve_world_settings(
            {**empty_cli, "mode": "hybrid", "biomes": True}, None)["biomes"])
        self.assertTrue(resolve_world_settings(
            {**empty_cli, "format": "morton", "mode": "hierarchical",
             "biomes": True}, None)["biomes"])
        for cli in ({"mode": "primitives", "biomes": True},
                    {"mode": "pruned", "biomes": True},
                    {"format": "morton", "mode": "fields", "biomes": True},
                    {"format": "morton", "mode": "csg", "biomes": True},
                    {"format": "wfc-tileset", "biomes": True}):
            resolved = resolve_world_settings({**empty_cli, **cli}, None)
            self.assertFalse(Config(password="u", **resolved).biomes)
        # Stored biomes world: matching CLI resumes, mismatch is rejected.
        with tempfile.TemporaryDirectory() as td:
            hier_path = Path(td) / "hier_biomes.sqlite3"
            hier_cfg = Config(password="u", admin_password="a", format="morton",
                              mode="hierarchical", preset="grove",
                              field="caverns", seed=9, biomes=True)
            store = ChunkStore(hier_path, hier_cfg.world_identity(),
                               settings=hier_cfg.persisted_settings())
            store.close()
            hier_meta = read_world_meta(hier_path)
            self.assertEqual(hier_meta["identity"]["biomes"], True)
            self.assertEqual(hier_meta["settings"]["biomes"], True)
            hier_resolved = resolve_world_settings(empty_cli, hier_meta)
            self.assertEqual(hier_resolved, hier_cfg.persisted_settings())
            with self.assertRaises(ValueError):
                resolve_world_settings(
                    {**empty_cli, "format": "morton", "mode": "hierarchical",
                     "biomes": False}, hier_meta)
            path = Path(td) / "biomes.sqlite3"
            cfg = Config(password="u", admin_password="a", preset="caves",
                         field="caverns", mode="wfc", seed=7, biomes=True,
                         db_path=path)
            store = ChunkStore(path, cfg.world_identity(),
                               settings=cfg.persisted_settings())
            store.close()
            meta = read_world_meta(path)
            self.assertEqual(meta["identity"]["biomes"], True)
            self.assertEqual(meta["settings"]["biomes"], True)
            resolved = resolve_world_settings(empty_cli, meta)
            self.assertEqual(resolved, cfg.persisted_settings())
            self.assertTrue(resolved["biomes"])
            resumed = resolve_world_settings(
                {**empty_cli, "biomes": True, "mode": "wfc",
                 "preset": "caves", "seed": 7}, meta)
            self.assertTrue(resumed["biomes"])
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "biomes": False}, meta)
            # A stored world without biomes rejects enabling it via CLI.
            plain_path = Path(td) / "plain.sqlite3"
            plain = Config(password="u", admin_password="a", preset="caves",
                           field="caverns", mode="wfc", seed=7,
                           db_path=plain_path)
            store = ChunkStore(plain_path, plain.world_identity(),
                               settings=plain.persisted_settings())
            store.close()
            plain_meta = read_world_meta(plain_path)
            self.assertFalse(plain_meta["settings"]["biomes"])
            self.assertFalse(
                resolve_world_settings(empty_cli, plain_meta)["biomes"])
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "biomes": True},
                                       plain_meta)
            # Legacy identities without a biomes key remain accepted.
            legacy_path = Path(td) / "legacy.sqlite3"
            legacy_ident = {
                "preset": "spires", "field": "spires", "seed": 3,
                "field_args": {"solidity": 0.35}, "attempts": 1,
            }
            legacy = ChunkStore(legacy_path, legacy_ident)
            legacy.close()
            legacy_meta = read_world_meta(legacy_path)
            self.assertFalse(legacy_meta["settings"]["biomes"])
            self.assertEqual(legacy_meta["identity"], legacy_ident)
            legacy_resolved = resolve_world_settings(empty_cli, legacy_meta)
            self.assertFalse(legacy_resolved["biomes"])
            self.assertFalse(resolve_world_settings(
                {**empty_cli, "biomes": False}, legacy_meta)["biomes"])
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "biomes": True},
                                       legacy_meta)

    def test_mixed_field_forces_biomes(self):
        from world_server.config import field_forces_biomes, world_identity_for
        self.assertTrue(field_forces_biomes("mixed"))
        self.assertFalse(field_forces_biomes("caverns"))
        for mode in ("wfc", "hybrid"):
            cfg = Config(password="u", mode=mode, field="mixed")
            self.assertTrue(cfg.biomes)
            self.assertEqual(cfg.world_identity()["biomes"], True)
            patched = apply_patch(
                Config(password="u", mode=mode, field="caverns",
                       biomes=False), {"field": "mixed"})
            self.assertTrue(patched.biomes)
            self.assertEqual(patched.world_identity()["biomes"], True)
            unforced = apply_patch(patched, {"biomes": False})
            self.assertTrue(unforced.biomes)
            self.assertTrue(apply_patch(patched, {"field": "caverns"}).biomes)
            # Non-WFC modes still ignore biomes even with field=mixed.
            for other in ("primitives", "pruned"):
                c = Config(password="u", mode=other, field="mixed")
                self.assertFalse(c.biomes)
                self.assertNotIn("biomes", c.world_identity())
        hier = Config(password="u", format="morton", mode="hierarchical",
                      field="mixed")
        self.assertTrue(hier.biomes)
        self.assertEqual(hier.world_identity()["biomes"], True)
        self.assertEqual(
            world_identity_for({"format": "morton", "preset": "caves",
                                "field": "mixed", "mode": "hierarchical",
                                "seed": 1, "solidity": 0.3,
                                "attempts": 4})["biomes"],
            True)
        # CLI/default resolution and apply_patch validation accept mixed.
        empty_cli = {k: None for k in
                     ("format", "preset", "field", "canopy", "biomes", "mode",
                      "seed", "solidity", "attempts", "csg_preset",
                      "view_radius", "view_height", "memory_chunks",
                      "lnh_chunks")}
        resolved = resolve_world_settings(
            {**empty_cli, "mode": "wfc", "field": "mixed", "biomes": False},
            None)
        self.assertTrue(resolved["biomes"])
        self.assertTrue(apply_patch(
            Config(password="u", mode="wfc", field="mixed"),
            {"field": "mixed", "biomes": False}).biomes)

    def test_morton_hierarchical_identity_and_store(self):
        from world_server.config import (
            HIER_VERSION, WORLD_MODES, csg_presets_for_mode_format,
            modes_for_format, morton_modes, world_identity_for,
        )
        self.assertEqual(
            WORLD_MODES, ("wfc", "hybrid", "primitives", "pruned"))
        self.assertEqual(morton_modes(), (
            "fields", "csg", "graph", "percolation", "regions",
            "hierarchical"))
        self.assertEqual(modes_for_format("morton"),
                         ("fields", "csg", "graph", "percolation", "regions",
                          "hierarchical"))
        self.assertEqual(csg_presets_for_mode_format("hierarchical", "morton"),
                         ())
        cfg = Config(password="u", admin_password="a", format="morton",
                     mode="hierarchical", preset="grove", field="caverns",
                     seed=9, solidity=0.4, attempts=3)
        self.assertEqual(cfg.csg_preset, "garden")
        ident = cfg.world_identity()
        self.assertEqual(ident, {
            "format": "morton",
            "preset": "grove",
            "field": "caverns",
            "seed": 9,
            "field_args": {"solidity": 0.4},
            "attempts": 3,
            "mode": "hierarchical",
            "hier_version": HIER_VERSION,
        })
        self.assertNotIn("csg_preset", ident)
        self.assertNotIn("morton_version", ident)
        # CSG preset is hidden/ignored for hierarchical and does not affect
        # identity or validation.
        other = apply_patch(cfg, {"csg_preset": "spires"})
        self.assertEqual(other.csg_preset, "garden")
        self.assertEqual(other.world_identity(), ident)
        # Hierarchical is not a chunks-format mode.
        with self.assertRaises(ValueError):
            Config(password="u", mode="hierarchical")
        with self.assertRaises(ValueError):
            apply_patch(Config(password="u"), {"mode": "hierarchical"})
        switched = apply_patch(Config(password="u"), {
            "format": "morton", "mode": "hierarchical"})
        self.assertEqual((switched.format, switched.mode, switched.csg_preset),
                         ("morton", "hierarchical", "garden"))
        self.assertEqual(switched.world_identity()["mode"], "hierarchical")
        # A hierarchical database stores 4096-byte final voxel payloads.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "hier.sqlite3"
            store = ChunkStore(path, ident, settings=cfg.persisted_settings())
            payload = bytes([5]) * 4096
            self.assertEqual(store.put_payload((0, 0, 0), payload), payload)
            self.assertEqual(store.get_payload((0, 0, 0)), payload)
            self.assertEqual(store.stats()["payload_bytes"], 4096)
            store.close()
            meta = read_world_meta(path)
            self.assertEqual(meta["identity"], ident)
            self.assertEqual(meta["settings"]["mode"], "hierarchical")
            self.assertEqual(meta["settings"]["format"], "morton")
            self.assertEqual(meta["settings"]["field"], "caverns")
            self.assertEqual(meta["settings"]["attempts"], 3)
            with self.assertRaises(StoreError):
                ChunkStore(path, Config(password="u", mode="wfc").world_identity())
        # world_identity_for normalises morton hierarchical settings too.
        norm = world_identity_for({"format": "morton", "preset": "caves",
                                   "field": "terrain", "mode": "hierarchical",
                                   "seed": 1, "solidity": 0.3, "attempts": 4})
        self.assertEqual(norm["mode"], "hierarchical")
        self.assertEqual(norm["hier_version"], HIER_VERSION)
        self.assertEqual(norm["field"], "terrain")
        self.assertEqual(norm["attempts"], 4)
        self.assertNotIn("csg_preset", norm)
        fresh = resolve_world_settings(
            {k: None for k in
             ("format", "preset", "field", "canopy", "biomes", "mode",
              "seed", "solidity", "attempts", "csg_preset", "view_radius",
              "view_height", "memory_chunks", "lnh_chunks")}
            | {"format": "morton", "mode": "hierarchical"}, None)
        self.assertEqual((fresh["format"], fresh["mode"], fresh["csg_preset"]),
                         ("morton", "hierarchical", "garden"))

    def test_old_layer_geometry_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "old.sqlite3"
            old_ident = {"preset": "grove", "field": "canopy", "mode": "primitives",
                         "seed": 1}
            store = ChunkStore(path, old_ident,
                               settings={"mode": "primitives", "seed": 1})
            store.put_payload((0, 0, 0), bytes([1]) * 4096)
            store.close()
            cfg = Config(password="u", admin_password="a", preset="grove",
                         field="canopy", mode="primitives", seed=1,
                         db_path=path)
            with self.assertRaises(StoreError):
                ChunkStore(path, cfg.world_identity())

    def test_store_reset_clears_chunks_and_identity(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.sqlite3"
            store = ChunkStore(path, {"seed": 1}, settings={"seed": 1, "preset": "caves"})
            store.put_tiles((0, 0, 0), bytes([1]) * 512)
            new_settings = {"format": "chunks", "preset": "islands",
                            "field": "terrain", "canopy": True, "biomes": True,
                            "mode": "wfc", "seed": 2,
                            "solidity": 0.4, "attempts": 2, "csg_preset": "garden",
                            "view_radius": 0, "view_height": 0,
                            "memory_chunks": 7, "lnh_chunks": 3}
            store.reset({"preset": "islands", "field": "terrain", "seed": 2,
                         "field_args": {"solidity": 0.4}, "attempts": 2,
                         "canopy": True, "biomes": True},
                        settings=new_settings)
            self.assertEqual(store.stats()["chunks"], 0)
            self.assertIsNone(store.get_tiles((0, 0, 0)))
            meta = read_world_meta(path)
            self.assertEqual(meta["settings"], new_settings)
            self.assertEqual(meta["settings"]["biomes"], True)
            self.assertEqual(meta["identity"]["preset"], "islands")
            self.assertEqual(meta["identity"]["biomes"], True)
            store.put_tiles((0, 0, 0), bytes([2]) * 512)
            store.close()
            store = ChunkStore(path, {"preset": "islands", "field": "terrain", "seed": 2,
                                      "field_args": {"solidity": 0.4}, "attempts": 2,
                                      "canopy": True, "biomes": True})
            self.assertEqual(store.get_tiles((0, 0, 0)), bytes([2]) * 512)
            store.close()
            with self.assertRaises(StoreError):
                ChunkStore(path, {"seed": 1})

    def test_morton_format_settings_identity_and_store(self):
        from world_server.config import WORLD_FORMATS, world_identity_for
        self.assertEqual(WORLD_FORMATS, ("chunks", "morton", "wfc-tileset"))
        default_cfg = Config(password="u", admin_password="a")
        self.assertEqual((default_cfg.preset, default_cfg.mode,
                          default_cfg.csg_preset),
                         ("grove", "primitives", "spires"))
        self.assertEqual(default_cfg.world_identity(), {
            "preset": "grove", "field": "caverns", "seed": 20260214,
            "field_args": {"solidity": 0.30}, "attempts": 4,
            "mode": "primitives", "csg_preset": "spires",
            "csg_version": CSG_GEOMETRY_VERSION,
        })
        cfg = Config(password="u", admin_password="a",
                     preset="caves", mode="wfc")
        # Legacy chunks identity stays byte-compatible (no format key).
        self.assertNotIn("format", cfg.world_identity())
        self.assertEqual(cfg.world_identity(), {
            "preset": "caves", "field": "caverns", "seed": 20260214,
            "field_args": {"solidity": 0.30}, "attempts": 4,
        })
        # Morton defaults: mode fields, preset hills; identity carries format,
        # mode, csg_preset and morton_version and ignores field/attempts.
        mcfg = Config(password="u", admin_password="a", format="morton",
                      mode="fields")
        self.assertEqual(mcfg.csg_preset, "hills")
        self.assertEqual(mcfg.public_world()["format"], "morton")
        mid = mcfg.world_identity()
        self.assertEqual(mid["format"], "morton")
        self.assertEqual(mid["mode"], "fields")
        self.assertEqual(mid["csg_preset"], "hills")
        self.assertEqual(mid["morton_version"], 1)
        self.assertNotIn("field", mid)
        self.assertNotIn("attempts", mid)
        csg = Config(password="u", admin_password="a", format="morton",
                     mode="csg")
        self.assertEqual(csg.csg_preset, "garden")
        self.assertEqual(csg.world_identity()["csg_preset"], "garden")
        # Invalid format/mode/csg_preset combinations are rejected.
        for kw in (
            {"format": "morton", "mode": "wfc"},
            {"format": "morton", "mode": "fields", "csg_preset": "garden"},
            {"format": "morton", "mode": "csg", "csg_preset": "hills"},
            {"format": "chunks", "mode": "fields"},
            {"format": "chunks", "mode": "csg"},
            {"format": "bogus"},
        ):
            with self.assertRaises(ValueError, msg=repr(kw)):
                Config(password="u", admin_password="a", **kw)
        # apply_patch format switching auto-defaults mode and csg_preset.
        morton = apply_patch(cfg, {"format": "morton"})
        self.assertEqual((morton.format, morton.mode, morton.csg_preset),
                         ("morton", "fields", "hills"))
        back = apply_patch(morton, {"format": "chunks"})
        self.assertEqual((back.format, back.mode, back.csg_preset),
                         ("chunks", "primitives", "spires"))
        morton_csg = apply_patch(cfg, {"format": "morton", "mode": "csg"})
        self.assertEqual((morton_csg.mode, morton_csg.csg_preset),
                         ("csg", "garden"))
        explicit = apply_patch(cfg, {"format": "morton", "mode": "fields",
                                     "csg_preset": "caverns"})
        self.assertEqual(explicit.csg_preset, "caverns")
        with self.assertRaises(ValueError):
            apply_patch(cfg, {"format": "morton", "mode": "wfc"})
        with self.assertRaises(ValueError):
            apply_patch(cfg, {"format": "morton", "mode": "csg",
                              "csg_preset": "hills"})
        with self.assertRaises(ValueError):
            apply_patch(cfg, {"format": "nope"})
        with self.assertRaises(ValueError):
            apply_patch(morton, {"mode": "primitives"})
        # Changing mode within morton defaults an incompatible csg_preset.
        switched = apply_patch(explicit, {"mode": "csg"})
        self.assertEqual((switched.mode, switched.csg_preset),
                         ("csg", "garden"))
        # field/attempts are stored but do not affect morton identity; preset,
        # seed, solidity and mode do.
        ignored = apply_patch(explicit, {"field": "terrain", "attempts": 9})
        self.assertEqual(ignored.world_identity(), explicit.world_identity())
        self.assertNotEqual(apply_patch(explicit, {"preset": "grove"}).world_identity(),
                            explicit.world_identity())
        self.assertNotEqual(apply_patch(explicit, {"seed": 2}).world_identity(),
                            explicit.world_identity())
        self.assertNotEqual(apply_patch(explicit, {"solidity": 0.7}).world_identity(),
                            explicit.world_identity())
        # Store payload size is 4096 for morton and meta includes format.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "morton.sqlite3"
            store = ChunkStore(path, explicit.world_identity(),
                               settings=explicit.persisted_settings())
            payload = bytes([4]) * 4096
            self.assertEqual(store.put_payload((0, 0, 0), payload), payload)
            self.assertEqual(store.stats()["payload_bytes"], 4096)
            store.close()
            meta = read_world_meta(path)
            self.assertEqual(meta["identity"]["format"], "morton")
            self.assertEqual(meta["settings"]["format"], "morton")
            self.assertEqual(meta["settings"]["csg_preset"], "caverns")
            with self.assertRaises(StoreError):
                ChunkStore(path, cfg.world_identity())
            # world_identity_for normalises omitted morton defaults too.
            norm = world_identity_for({"format": "morton", "preset": "caves",
                                       "seed": 1, "solidity": 0.3})
            self.assertEqual(norm["mode"], "fields")
            self.assertEqual(norm["csg_preset"], "hills")

    def test_graph_native_morton_modes_identity_and_validation(self):
        from world_server.config import (
            GRAPH_WORLD_VERSION, all_csg_presets,
            all_csg_presets_for_format, all_world_modes,
            csg_presets_for_mode_format, default_csg_preset_for,
            mode_uses_biomes, morton_modes, morton_presets_for_mode,
            world_identity_for,
        )
        expected = {
            "graph": ("chambers", "bridges"),
            "percolation": ("caverns", "channels"),
            "regions": ("hills", "caverns"),
        }
        self.assertEqual(morton_modes(), (
            "fields", "csg", "graph", "percolation", "regions",
            "hierarchical"))
        for mode, presets in expected.items():
            self.assertIn(mode, all_world_modes())
            self.assertEqual(morton_presets_for_mode(mode), presets)
            self.assertEqual(csg_presets_for_mode_format(mode, "morton"),
                             presets)
            self.assertEqual(default_csg_preset_for(mode, "morton"),
                             presets[0])
            self.assertFalse(mode_uses_biomes("morton", mode))
            cfg = Config(password="u", admin_password="a", format="morton",
                         mode=mode, preset="caves", seed=7, solidity=0.4,
                         biomes=True, canopy=True, field="terrain",
                         attempts=9)
            self.assertEqual(cfg.mode, mode)
            self.assertEqual(cfg.csg_preset, presets[0])
            self.assertFalse(cfg.biomes)
            ident = cfg.world_identity()
            self.assertEqual(ident, {
                "format": "morton",
                "preset": "caves",
                "seed": 7,
                "field_args": {"solidity": 0.4},
                "mode": mode,
                "csg_preset": presets[0],
                "graph_version": GRAPH_WORLD_VERSION,
            })
            self.assertNotIn("morton_version", ident)
            self.assertNotIn("biomes", ident)
            # Irrelevant fields do not change the identity.
            ignored = apply_patch(cfg, {
                "field": "caverns", "attempts": 3, "canopy": True,
                "biomes": True,
            })
            self.assertEqual(ignored.world_identity(), ident)
            # Preset and mode distinguish identities; default and explicit
            # presets differ.
            other_preset = apply_patch(cfg, {"csg_preset": presets[1]})
            self.assertEqual(other_preset.csg_preset, presets[1])
            self.assertEqual(other_preset.world_identity()["csg_preset"],
                             presets[1])
            self.assertNotEqual(other_preset.world_identity(), ident)
            # Invalid presets from another mode are rejected.
            with self.assertRaises(ValueError):
                Config(password="u", admin_password="a", format="morton",
                       mode=mode, csg_preset="garden")
            with self.assertRaises(ValueError):
                apply_patch(cfg, {"csg_preset": "garden"})
        # All three modes are distinct worlds even with the same settings.
        identities = [
            Config(password="u", admin_password="a", format="morton",
                   mode=mode, preset="caves", seed=1, solidity=0.3
                   ).world_identity()
            for mode in expected
        ]
        self.assertEqual(len({repr(sorted(i.items()))
                              for i in identities}), 3)
        # New presets are exposed in the union for CLI choices.
        union = all_csg_presets_for_format("morton")
        for presets in expected.values():
            for preset in presets:
                self.assertIn(preset, union)
        for preset in ("chambers", "bridges", "channels"):
            self.assertIn(preset, all_csg_presets())
        # CLI/default resolution accepts new modes and their default presets.
        empty_cli = {k: None for k in
                     ("format", "preset", "field", "canopy", "biomes", "mode",
                      "seed", "solidity", "attempts", "csg_preset",
                      "view_radius", "view_height", "memory_chunks",
                      "lnh_chunks")}
        for mode, presets in expected.items():
            resolved = resolve_world_settings(
                {**empty_cli, "format": "morton", "mode": mode}, None)
            self.assertEqual((resolved["format"], resolved["mode"],
                              resolved["csg_preset"]),
                             ("morton", mode, presets[0]))
            self.assertFalse(resolved["biomes"])
            with self.assertRaises(ValueError):
                resolve_world_settings(
                    {**empty_cli, "format": "morton", "mode": mode,
                     "csg_preset": "garden"}, None)
        with self.assertRaises(ValueError):
            resolve_world_settings(
                {**empty_cli, "format": "morton", "mode": "bogus"}, None)
        # world_identity_for normalises invalid/omitted presets.
        ident = world_identity_for({
            "format": "morton", "mode": "graph", "preset": "caves",
            "seed": 2, "solidity": 0.5, "csg_preset": "garden",
        })
        self.assertEqual(ident["csg_preset"], "chambers")
        self.assertEqual(ident["graph_version"], GRAPH_WORLD_VERSION)

    def test_wfc_tileset_config_identity_settings_and_store(self):
        from world_server.config import (
            TILESET_GALLERY_VERSION, all_csg_presets_for_format,
            all_world_modes, csg_presets_for_mode_format,
            default_csg_preset_for, default_mode_for, modes_for_format,
            world_identity_for,
        )
        self.assertEqual(modes_for_format("wfc-tileset"), ("fine", "macro"))
        self.assertEqual(default_mode_for("wfc-tileset"), "fine")
        self.assertEqual(default_mode_for("chunks"), "primitives")
        self.assertEqual(default_mode_for("morton"), "fields")
        self.assertIn("fine", all_world_modes())
        self.assertIn("macro", all_world_modes())
        for mode in ("fine", "macro"):
            self.assertEqual(
                csg_presets_for_mode_format(mode, "wfc-tileset"), ())
            self.assertEqual(
                default_csg_preset_for(mode, "wfc-tileset"), "garden")
        self.assertEqual(all_csg_presets_for_format("wfc-tileset"), ())
        # Config defaults to fine for wfc-tileset and hides a garden CSG default.
        default_cfg = Config(password="u", admin_password="a",
                             format="wfc-tileset")
        self.assertEqual(default_cfg.mode, "fine")
        self.assertEqual(default_cfg.csg_preset, "garden")
        cfg = Config(password="u", admin_password="a", format="wfc-tileset",
                     mode="fine", preset="islands", field="canopy", seed=9,
                     solidity=0.4, attempts=3)
        ident = cfg.world_identity()
        self.assertEqual(ident, {
            "format": "wfc-tileset",
            "preset": "islands",
            "mode": "fine",
            "gallery_version": TILESET_GALLERY_VERSION,
        })
        self.assertEqual(ident, world_identity_for({
            "format": "wfc-tileset", "preset": "islands", "mode": "fine",
            "field": "terrain", "seed": 123, "solidity": 0.9,
            "attempts": 7, "csg_preset": "spires",
        }))
        # Irrelevant generation fields do not affect the identity.
        ignored = apply_patch(cfg, {
            "field": "terrain", "seed": 2, "solidity": 0.7,
            "attempts": 9, "csg_preset": "spires",
        })
        self.assertEqual(ignored.csg_preset, "garden")
        self.assertEqual(ignored.world_identity(), ident)
        # Preset and mode do affect it; mode switches validate.
        self.assertNotEqual(
            apply_patch(cfg, {"preset": "grove"}).world_identity(), ident)
        macro = apply_patch(cfg, {"mode": "macro", "preset": "grove"})
        self.assertEqual((macro.mode, macro.preset), ("macro", "grove"))
        self.assertEqual(macro.world_identity(), {
            "format": "wfc-tileset",
            "preset": "grove",
            "mode": "macro",
            "gallery_version": TILESET_GALLERY_VERSION,
        })
        for kw in ({"format": "wfc-tileset", "mode": "wfc"},
                   {"format": "wfc-tileset", "mode": "fields"},
                   {"format": "wfc-tileset", "mode": "nope"}):
            with self.assertRaises(ValueError, msg=repr(kw)):
                Config(password="u", admin_password="a", **kw)
        for bad in ({"format": "wfc-tileset", "mode": "wfc"},
                    {"format": "wfc-tileset", "mode": "macro",
                     "csg_preset": "spires"}):
            if "csg_preset" in bad:
                # CSG preset is hidden/ignored for the gallery, not rejected.
                patched = apply_patch(Config(password="u"), bad)
                self.assertEqual(patched.csg_preset, "garden")
            else:
                with self.assertRaises(ValueError, msg=repr(bad)):
                    apply_patch(Config(password="u"), bad)
        with self.assertRaises(ValueError):
            apply_patch(cfg, {"mode": "wfc"})
        # Switching format defaults the gallery mode to fine and back to wfc.
        switched = apply_patch(Config(password="u"), {
            "format": "wfc-tileset"})
        self.assertEqual((switched.format, switched.mode, switched.csg_preset),
                         ("wfc-tileset", "fine", "garden"))
        back = apply_patch(switched, {"format": "chunks"})
        self.assertEqual((back.format, back.mode, back.csg_preset),
                         ("chunks", "primitives", "spires"))
        # CLI/default resolution.
        empty_cli = {k: None for k in
                     ("format", "preset", "field", "canopy", "biomes", "mode",
                      "seed", "solidity", "attempts", "csg_preset",
                      "view_radius", "view_height", "memory_chunks",
                      "lnh_chunks")}
        fresh = resolve_world_settings(
            {**empty_cli, "format": "wfc-tileset", "preset": "arches"}, None)
        self.assertEqual((fresh["format"], fresh["preset"], fresh["mode"],
                          fresh["csg_preset"]),
                         ("wfc-tileset", "arches", "fine", "garden"))
        macro_fresh = resolve_world_settings(
            {**empty_cli, "format": "wfc-tileset", "mode": "macro",
             "preset": "caves"}, None)
        self.assertEqual((macro_fresh["mode"], macro_fresh["preset"]),
                         ("macro", "caves"))
        # 4096-byte voxel payloads and derived DB metadata.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gallery.sqlite3"
            store = ChunkStore(path, ident, settings=cfg.persisted_settings())
            payload = bytes([6]) * 4096
            self.assertEqual(store.put_payload((0, 0, 0), payload), payload)
            self.assertEqual(store.get_payload((0, 0, 0)), payload)
            self.assertEqual(store.stats()["payload_bytes"], 4096)
            store.close()
            meta = read_world_meta(path)
            self.assertEqual(meta["identity"], ident)
            self.assertEqual(meta["settings"]["format"], "wfc-tileset")
            self.assertEqual(meta["settings"]["mode"], "fine")
            self.assertEqual(meta["settings"]["preset"], "islands")
            resolved = resolve_world_settings(empty_cli, meta)
            self.assertEqual(resolved, cfg.persisted_settings())
            resolved_flags = resolve_world_settings(
                {**empty_cli, "format": "wfc-tileset", "mode": "fine",
                 "preset": "islands"}, meta)
            self.assertEqual(resolved_flags["format"], "wfc-tileset")
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "format": "chunks"}, meta)
            # Identity-only DB (no settings meta) still derives sane defaults.
            bare_path = Path(td) / "bare.sqlite3"
            bare = ChunkStore(bare_path, ident)
            bare.close()
            bare_meta = read_world_meta(bare_path)
            self.assertEqual(bare_meta["settings"]["format"], "wfc-tileset")
            self.assertEqual(bare_meta["settings"]["mode"], "fine")
            self.assertEqual(bare_meta["settings"]["preset"], "islands")
            self.assertEqual(bare_meta["settings"]["csg_preset"], "garden")
            bare_resolved = resolve_world_settings(empty_cli, bare_meta)
            self.assertEqual(bare_resolved["mode"], "fine")

    def test_resolve_world_settings_format(self):
        empty_cli = {k: None for k in
                     ("format", "preset", "field", "canopy", "biomes", "mode",
                      "seed", "solidity", "attempts", "csg_preset",
                      "view_radius", "view_height", "memory_chunks",
                      "lnh_chunks")}
        fresh = resolve_world_settings(empty_cli, None)
        self.assertEqual(fresh["format"], "chunks")
        self.assertEqual(fresh["mode"], "primitives")
        self.assertEqual(fresh["csg_preset"], "spires")
        mfresh = resolve_world_settings({**empty_cli, "format": "morton"}, None)
        self.assertEqual((mfresh["format"], mfresh["mode"], mfresh["csg_preset"]),
                         ("morton", "fields", "hills"))
        mcsg = resolve_world_settings(
            {**empty_cli, "format": "morton", "mode": "csg"}, None)
        self.assertEqual((mcsg["mode"], mcsg["csg_preset"]), ("csg", "garden"))
        mexplicit = resolve_world_settings(
            {**empty_cli, "format": "morton", "mode": "fields",
             "csg_preset": "caverns"}, None)
        self.assertEqual(mexplicit["csg_preset"], "caverns")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "morton.sqlite3"
            cfg = Config(password="u", admin_password="a", format="morton",
                         mode="csg", csg_preset="spires", seed=5,
                         solidity=0.4, field="caverns", attempts=3)
            store = ChunkStore(path, cfg.world_identity(),
                               settings=cfg.persisted_settings())
            store.close()
            meta = read_world_meta(path)
            self.assertEqual(meta["settings"]["format"], "morton")
            resolved = resolve_world_settings(empty_cli, meta)
            self.assertEqual(resolved, cfg.persisted_settings())
            # Matching CLI flags resume the same morton world.
            resolved = resolve_world_settings(
                {**empty_cli, "format": "morton", "mode": "csg",
                 "csg_preset": "spires", "seed": 5, "solidity": 0.4}, meta)
            self.assertEqual(resolved["format"], "morton")
            # Switching the stored world's format via CLI is refused.
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "format": "chunks"}, meta)
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "format": "morton",
                                        "mode": "fields"}, meta)
            # A legacy chunks DB (no format key) resumes as chunks.
            legacy_path = Path(td) / "legacy.sqlite3"
            legacy = ChunkStore(legacy_path, {
                "preset": "spires", "field": "spires", "seed": 3,
                "field_args": {"solidity": 0.35}, "attempts": 1})
            legacy.close()
            legacy_meta = read_world_meta(legacy_path)
            self.assertEqual(legacy_meta["settings"]["format"], "chunks")
            legacy_resolved = resolve_world_settings(empty_cli, legacy_meta)
            self.assertEqual(legacy_resolved["format"], "chunks")
            self.assertEqual(legacy_resolved["mode"], "wfc")

    def test_restart_settings_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.sqlite3"
            cfg = Config(password="u", admin_password="a", preset="arches",
                         field="uniform", seed=7, solidity=0.45, attempts=2,
                         view_radius=3, view_height=2, memory_chunks=11,
                         lnh_chunks=5, db_path=path)
            store = ChunkStore(path, cfg.world_identity(),
                               settings=cfg.persisted_settings())
            store.put_tiles((0, 0, 0), bytes([3]) * 512)
            store.close()
            meta = read_world_meta(path)
            empty_cli = {k: None for k in
                         ("preset", "field", "canopy", "biomes", "mode",
                          "seed", "solidity", "attempts", "csg_preset",
                          "view_radius", "view_height", "memory_chunks",
                          "lnh_chunks")}
            # A restart without world flags resumes the stored admin settings.
            resolved = resolve_world_settings(empty_cli, meta)
            self.assertEqual(resolved, cfg.persisted_settings())
            # Runtime limits can be overridden while resuming the same world.
            resolved = resolve_world_settings(
                {**empty_cli, "view_radius": 0, "view_height": 4,
                 "memory_chunks": 4}, meta)
            self.assertEqual(resolved["view_radius"], 0)
            self.assertEqual(resolved["view_height"], 4)
            self.assertEqual(resolved["memory_chunks"], 4)
            self.assertEqual(resolved["preset"], "arches")
            # Matching generation flags are accepted; mismatching ones are not.
            resolved = resolve_world_settings(
                {**empty_cli, "preset": "arches", "field": "uniform", "seed": 7,
                 "solidity": 0.45, "attempts": 2}, meta)
            self.assertEqual(resolved["preset"], "arches")
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "preset": "caves"}, meta)
            # Without a DB, built-in defaults + flags are used; the CSG
            # preset default follows the selected mode.
            fresh = resolve_world_settings(empty_cli, None)
            self.assertEqual((fresh["preset"], fresh["field"]), ("grove", "caverns"))
            self.assertEqual(fresh["mode"], "primitives")
            self.assertEqual(fresh["csg_preset"], "spires")
            fresh_pruned = resolve_world_settings({**empty_cli, "mode": "pruned"}, None)
            self.assertEqual(fresh_pruned["csg_preset"], "lattice")
            fresh_pruned_explicit = resolve_world_settings(
                {**empty_cli, "mode": "pruned", "csg_preset": "coral"}, None)
            self.assertEqual(fresh_pruned_explicit["csg_preset"], "coral")
            # Legacy DBs (identity only, no settings meta) still resolve.
            legacy = ChunkStore(path.with_name("legacy.sqlite3"),
                                {"preset": "spires", "field": "spires", "seed": 3,
                                 "field_args": {"solidity": 0.35}, "attempts": 1})
            legacy.close()
            legacy_meta = read_world_meta(path.with_name("legacy.sqlite3"))
            legacy_resolved = resolve_world_settings(empty_cli, legacy_meta)
            self.assertEqual((legacy_resolved["preset"], legacy_resolved["seed"],
                              legacy_resolved["solidity"]), ("spires", 3, 0.35))

    def test_memory_store_roundtrip_and_reset(self):
        store = MemoryStore()
        self.assertEqual(store.mode, "memory")
        self.assertEqual(store.stats(), {"chunks": 0, "payload_bytes": 0, "bytes": 0})
        first = bytes([1]) * 512
        self.assertEqual(store.put_tiles((0, 0, 0), first), first)
        self.assertEqual(store.put_tiles((0, 0, 0), bytes([2]) * 512), first)
        self.assertEqual(store.get_tiles((0, 0, 0)), first)
        self.assertTrue(store.has_tiles((0, 0, 0)))
        self.assertEqual(store.stats()["bytes"], 512)
        store.reset({"ignored": True}, settings={"ignored": True})
        self.assertIsNone(store.get_tiles((0, 0, 0)))
        self.assertEqual(store.stats()["chunks"], 0)
        store.close()

    def test_fractional_cylindrical_view_radius_and_height(self):
        self.assertEqual(len(chunks_in_view((0, 0, 0), 0, 0)), 1)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 1, 1)), 15)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 1.5, 1.5)), 27)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 1.75, 1.75)), 27)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 2, 2)), 65)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 5, 5)), 891)
        # Radius controls only the XZ disk; height controls only dy.
        self.assertEqual(len(chunks_in_view((0, 0, 0), 1, 0)), 5)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 0, 2)), 5)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 2, 1)), 39)
        self.assertEqual(len(chunks_in_view((0, 0, 0), 1, 2)), 25)
        coords = chunks_in_view((3, -2, 5), 1.5, 1.5)
        self.assertEqual(coords[0], (3, -2, 5))
        self.assertEqual(set(coords), {
            (3 + dx, -2 + dy, 5 + dz)
            for dx in range(-1, 2) for dy in range(-1, 2) for dz in range(-1, 2)
            if dx * dx + dz * dz <= 1.5 * 1.5 and abs(dy) <= 1.5
        })
        # Radius 1, height 1 includes vertical neighbours outside the old
        # sphere; height 0 limits the view to the horizontal layer.
        self.assertIn((1, -1, 0), set(chunks_in_view((0, 0, 0), 1, 1)))
        self.assertIn((0, -1, 1), set(chunks_in_view((0, 0, 0), 1, 1)))
        self.assertNotIn((1, 0, 1), set(chunks_in_view((0, 0, 0), 1, 1)))
        self.assertNotIn((0, -2, 0), set(chunks_in_view((0, 0, 0), 1, 1)))
        self.assertNotIn((0, -1, 0), set(chunks_in_view((0, 0, 0), 1, 0)))
        self.assertIn((1, 0, 0), set(chunks_in_view((0, 0, 0), 1, 0)))
        self.assertIn((0, -2, 0), set(chunks_in_view((0, 0, 0), 0, 2)))
        self.assertNotIn((1, 0, 0), set(chunks_in_view((0, 0, 0), 0, 2)))
        for bad in (-1, float("nan")):
            with self.assertRaises(ValueError):
                chunks_in_view((0, 0, 0), bad, 1)
            with self.assertRaises(ValueError):
                chunks_in_view((0, 0, 0), 1, bad)

    def test_view_env_expands_with_radius_and_height(self):
        from world_server.hub import WorldHub
        base = {"drawDistance": 9, "fogFar": 72.0, "voxelScale": 0.5}
        same = WorldHub._env_for_view(base, 3, 3)
        self.assertEqual(same["drawDistance"], 9)
        self.assertEqual(same["fogFar"], 72.0)
        far = WorldHub._env_for_view(base, 10, 4)
        need = (2.0 * 10 ** 2 + 4 ** 2) ** 0.5 + 2.0
        self.assertAlmostEqual(far["drawDistance"], need)
        self.assertAlmostEqual(far["fogFar"], need * 16.0 * 0.5)
        tall = WorldHub._env_for_view(base, 3, 10)
        tall_need = (2.0 * 3 ** 2 + 10 ** 2) ** 0.5 + 2.0
        self.assertAlmostEqual(tall["drawDistance"], tall_need)
        self.assertEqual(base["drawDistance"], 9)
        self.assertEqual(base["fogFar"], 72.0)

    def test_layer_payload_roundtrip_and_stats(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "layers.sqlite3"
            ident = {"preset": "grove", "field": "canopy", "mode": "primitives",
                     "seed": 1}
            store = ChunkStore(path, ident, settings={"mode": "primitives"})
            payload = bytes((i * 7) % 5 for i in range(4096))
            self.assertEqual(store.put_payload((1, 2, 3), payload), payload)
            self.assertEqual(store.get_payload((1, 2, 3)), payload)
            self.assertEqual(store.get_tiles((1, 2, 3)), payload)
            self.assertEqual(store.get_payload_many([(1, 2, 3)])[(1, 2, 3)], payload)
            self.assertEqual(store.stats()["payload_bytes"], 4096)
            with self.assertRaises(ValueError):
                store.put_payload((0, 0, 0), b"x" * 123)
            with self.assertRaises(ValueError):
                store.put_tiles((0, 0, 0), payload)
            store.close()
            meta = read_world_meta(path)
            self.assertEqual(meta["identity"]["mode"], "primitives")
            self.assertEqual(meta["settings"]["mode"], "primitives")
            with self.assertRaises(StoreError):
                ChunkStore(path, {"preset": "grove", "field": "canopy", "seed": 1})

    def test_memory_store_layer_payload(self):
        store = MemoryStore()
        payload = bytes([2]) * 4096
        self.assertEqual(store.put_payload((0, 0, 0), payload), payload)
        self.assertEqual(store.stats()["bytes"], 4096)
        self.assertEqual(store.get_payload((0, 0, 0)), payload)
        with self.assertRaises(ValueError):
            store.put_payload((1, 0, 0), b"x" * 3)
        store.close()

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
