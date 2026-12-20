"""Chunk service: canonical store + RAM cache + failure cooldowns."""
from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np

from .chunks import tiles_to_voxels
from .protocol import CHUNK_VOXELS
from .store import ChunkStore


class ChunkService:
    """Owns the canonical store and the hot payload cache.

    ``get_payload``/cache methods are called from the event-loop thread;
    ``generate_blocking`` is called from the single GPC worker thread.
    """

    def __init__(self, store: ChunkStore, generator, tileset, *,
                 memory_chunks: int = 2000, failure_cooldown: float = 30.0):
        self.store = store
        self.generator = generator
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
        """Return the canonical tiles of ``coords``, generating if absent."""
        coords = tuple(int(c) for c in coords)
        existing = self.store.get_tiles(coords)
        if existing is not None:
            return existing
        tiles, meta = self.generator.generate(coords)
        canonical = self.store.put_tiles(
            coords, tiles,
            tolerance=int(meta.get("tolerance", 0)),
            attempts=int(meta.get("attempts", 1)),
        )
        self._lnh_snapshot = self._safe_lnh_stats()
        return canonical

    def lnh_stats(self) -> dict:
        return dict(self._lnh_snapshot)

    # -- payload cache (event-loop thread) ---------------------------------
    def payload_from_tiles(self, tiles: bytes) -> bytes:
        return tiles_to_voxels(tiles, self._materials)

    def _cache_put(self, coords, payload: bytes) -> None:
        self._cache[coords] = payload
        self._cache.move_to_end(coords)
        while len(self._cache) > self.memory_limit:
            self._cache.popitem(last=False)
            self.memory["evictions"] += 1

    def cache_put(self, coords, payload: bytes) -> None:
        coords = tuple(int(c) for c in coords)
        self._cache_put(coords, payload)

    def get_payload(self, coords) -> bytes | None:
        """Payload from RAM, else disk; ``None`` if the chunk was never made."""
        coords = tuple(int(c) for c in coords)
        payload = self._cache.get(coords)
        if payload is not None:
            self._cache.move_to_end(coords)
            self.memory["hits"] += 1
            return payload
        self.memory["misses"] += 1
        tiles = self.store.get_tiles(coords)
        if tiles is None:
            return None
        payload = self.payload_from_tiles(tiles)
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

    # -- admin reset (worker thread) ---------------------------------------
    def reset_blocking(self, config, tileset_factory):
        """Apply ``config`` to the GPC + store and drop all cached state.

        Runs in the single worker thread, with no generation job in flight.
        The tileset is built first so a bad preset fails before anything is
        cleared.  Returns the new tileset.
        """
        tileset = tileset_factory(config.preset)
        self.generator.reconfigure(
            tileset, seed=config.seed, field=config.field,
            field_args=config.field_args, attempts=config.attempts,
            lnh_chunks=config.lnh_chunks,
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
