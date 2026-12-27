"""Chunk service: canonical store + RAM cache + failure cooldowns."""
from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np

from wfc3d import canopy as cnp

from .chunks import tiles_to_voxels
from .protocol import CHUNK_VOXELS
from .store import ChunkStore


class ChunkService:
    """Owns the canonical store and the hot payload cache.

    ``get_payload``/cache methods are called from the event-loop thread;
    ``generate_blocking`` is called from the single GPC worker thread.
    """

    def __init__(self, store: ChunkStore, generator, tileset, *,
                 memory_chunks: int = 2000, failure_cooldown: float = 30.0,
                 generator_factory=None):
        self.store = store
        self.generator = generator
        self.generator_factory = generator_factory
        self.tileset = tileset
        self._materials = np.asarray(tileset.tile_materials(), dtype=np.uint8)
        self.memory_limit = int(memory_chunks)
        self.failure_cooldown = float(failure_cooldown)
        self._cache: "OrderedDict[tuple[int,int,int], bytes]" = OrderedDict()
        self.memory = {"hits": 0, "misses": 0, "evictions": 0}
        self._failed: dict[tuple[int, int, int], tuple[float, str]] = {}
        self._lnh_snapshot = self._safe_lnh_stats()
        self._last_error: str | None = None

    # -- generation (worker thread) ----------------------------------------
    def _safe_lnh_stats(self) -> dict:
        try:
            s = dict(self.generator.lnh_stats())
        except Exception:
            s = {"chunks": 0, "limit": 0, "cells": 0}
        return s

    def generate_blocking(self, coords) -> bytes:
        """Return the canonical payload of ``coords``, generating if absent.

        Standard WFC mode stores 512 tile ids; LNH layer modes store the
        already composed 4096-byte voxel payload.
        """
        coords = tuple(int(c) for c in coords)
        existing = self.store.get_payload(coords)
        if existing is not None:
            return existing
        payload, meta = self.generator.generate(coords)
        canonical = self.store.put_payload(
            coords, payload,
            tolerance=int(meta.get("tolerance", 0)),
            attempts=int(meta.get("attempts", 1)),
        )
        self._lnh_snapshot = self._safe_lnh_stats()
        return canonical

    def lnh_stats(self) -> dict:
        return dict(self._lnh_snapshot)

    # -- payload cache (event-loop thread) ---------------------------------
    def _canopy_settings(self) -> tuple[bool, int]:
        world = getattr(self.generator, "world", None)
        seed = int(getattr(self.generator, "seed", 0))
        if world is not None:
            seed = int(getattr(world, "seed", seed))
            use = getattr(world, "use_canopy",
                          getattr(self.generator, "canopy", False))
            return bool(use), seed
        return bool(getattr(self.generator, "canopy", False)), seed

    def payload_from_tiles(self, tiles: bytes, coords=None) -> bytes:
        if len(tiles) == CHUNK_VOXELS:
            # LNH layer modes and the Morton format already return final 16^3
            # material bytes (composed by hardware CSG / Morton LNH on the GPC).
            return bytes(tiles)
        raw = tiles_to_voxels(tiles, self._materials)
        use_canopy, seed = self._canopy_settings()
        if coords is not None and use_canopy:
            cx, cy, cz = (int(v) for v in coords)
            world = getattr(self.generator, "world", None)
            chunk = world.get((cx, cy, cz)) if world is not None else None
            if chunk is not None and chunk.canopy is not None:
                codes = cnp.unpack_mask(chunk.canopy)
            else:
                codes = cnp.compute_codes(cx, cy, cz, seed)
            vox = np.frombuffer(raw, dtype=np.uint8).reshape(16, 16, 16)
            return cnp.apply_overlay(vox, codes).tobytes()
        return raw

    def _cache_put(self, coords, payload: bytes) -> None:
        self._cache[coords] = payload
        self._cache.move_to_end(coords)
        while len(self._cache) > self.memory_limit:
            self._cache.popitem(last=False)
            self.memory["evictions"] += 1

    def cache_put(self, coords, payload: bytes) -> None:
        coords = tuple(int(c) for c in coords)
        self._cache_put(coords, payload)

    def get_cached_payload(self, coords) -> bytes | None:
        """Payload from RAM only (never touches disk); counts a cache hit."""
        coords = tuple(int(c) for c in coords)
        payload = self._cache.get(coords)
        if payload is not None:
            self._cache.move_to_end(coords)
            self.memory["hits"] += 1
        return payload

    def note_misses(self, count: int) -> None:
        if count > 0:
            self.memory["misses"] += int(count)

    def load_payloads_blocking(self, coords) -> dict[tuple[int, int, int], bytes]:
        """Load and convert several chunks from disk (worker/reader thread).

        Runs off the asyncio event loop.  Missing coordinates are simply absent
        from the returned mapping.
        """
        wanted = [tuple(int(v) for v in c) for c in coords]
        payloads = self.store.get_payload_many(wanted)
        return {c: self.payload_from_tiles(payload, c)
                for c, payload in payloads.items()}

    def get_payload(self, coords) -> bytes | None:
        """Payload from RAM, else disk; ``None`` if the chunk was never made."""
        coords = tuple(int(c) for c in coords)
        payload = self.get_cached_payload(coords)
        if payload is not None:
            return payload
        self.note_misses(1)
        stored = self.store.get_payload(coords)
        if stored is None:
            return None
        payload = self.payload_from_tiles(stored, coords)
        self._cache_put(coords, payload)
        return payload

    def memory_stats(self) -> dict:
        return {
            "chunks": len(self._cache),
            "limit": self.memory_limit,
            "bytes": len(self._cache) * CHUNK_VOXELS,
            "hits": self.memory["hits"],
            "misses": self.memory["misses"],
            "evictions": self.memory["evictions"],
        }

    def storage_stats(self) -> dict:
        """Canonical store stats, independent of disk vs ephemeral mode."""
        st = self.store.stats()
        if self.store.mode == "memory":
            return {
                "mode": "memory",
                "chunks": st["chunks"],
                "payload_bytes": st["payload_bytes"],
                "bytes": st["payload_bytes"],
            }
        return {
            "mode": "disk",
            "chunks": st["chunks"],
            "payload_bytes": st["payload_bytes"],
            "bytes": st["total_bytes"],
            "db_bytes": st["db_bytes"],
            "wal_bytes": st["wal_bytes"],
        }

    # -- live runtime settings ---------------------------------------------
    def set_lnh_limit_blocking(self, lnh_chunks: int) -> None:
        """Change the LNH retention limit on the worker thread (no reset)."""
        limit = max(1, int(lnh_chunks))
        fn = getattr(self.generator, "set_lnh_limit", None)
        if fn is not None:
            fn(limit)
        else:
            self.generator.lnh_limit = limit
        self._lnh_snapshot = self._safe_lnh_stats()

    def apply_runtime_config(self, config) -> None:
        """Apply view/storage limits without touching canonical chunks."""
        self.memory_limit = int(config.memory_chunks)
        while len(self._cache) > self.memory_limit:
            self._cache.popitem(last=False)
            self.memory["evictions"] += 1
        self.store.update_settings(config.persisted_settings())
        self._lnh_snapshot = self._safe_lnh_stats()

    # -- admin reset (worker thread) ---------------------------------------
    def reset_blocking(self, config, tileset_factory):
        """Apply ``config`` to the GPC + store and drop all cached state.

        Runs in the single worker thread, with no generation job in flight.
        The tileset is built first so a bad preset fails before anything is
        cleared.  Returns the new tileset.
        """
        tileset = tileset_factory(config.preset)
        formats = getattr(self.generator, "FORMATS", None)
        if (formats is not None and config.format not in formats
                and self.generator_factory is not None):
            # Crossing the GPC/gallery boundary needs a different generator
            # class (e.g. GpcGenerator cannot serve wfc-tileset and the
            # gallery generator cannot serve chunks/morton).  Build the new
            # generator first so a failure leaves the old one intact.
            new_generator = self.generator_factory(config, tileset)
            old_generator = self.generator
            self.generator = new_generator
            try:
                old_generator.close()
            except Exception:
                pass
        else:
            self.generator.reconfigure(
                tileset, seed=config.seed, field=config.field,
                field_args=config.field_args, canopy=config.canopy,
                biomes=config.biomes,
                attempts=config.attempts,
                lnh_chunks=config.lnh_chunks, mode=config.mode,
                csg_preset=config.csg_preset, format=config.format,
                preset=config.preset,
            )
        self.store.reset(config.world_identity(), settings=config.persisted_settings())
        self.tileset = tileset
        self._materials = np.asarray(tileset.tile_materials(), dtype=np.uint8)
        self.memory_limit = int(config.memory_chunks)
        self._cache.clear()
        self.memory = {"hits": 0, "misses": 0, "evictions": 0}
        self._failed.clear()
        self._last_error = None
        self._lnh_snapshot = self._safe_lnh_stats()
        return tileset

    # -- failure bookkeeping ------------------------------------------------
    def mark_failed(self, coords, message: str) -> None:
        coords = tuple(int(c) for c in coords)
        self._failed[coords] = (time.time(), str(message))
        self._last_error = str(message)

    def clear_failed(self, coords) -> None:
        self._failed.pop(tuple(int(c) for c in coords), None)

    def failed_recent(self, coords, now: float | None = None) -> bool:
        coords = tuple(int(c) for c in coords)
        entry = self._failed.get(coords)
        if entry is None:
            return False
        now = time.time() if now is None else now
        if now - entry[0] >= self.failure_cooldown:
            self._failed.pop(coords, None)
            return False
        return True

    def failure_message(self, coords) -> str | None:
        entry = self._failed.get(tuple(int(c) for c in coords))
        return None if entry is None else entry[1]

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def close(self) -> None:
        try:
            self.generator.close()
        finally:
            self.store.close()
