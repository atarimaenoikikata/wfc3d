"""GPC-backed chunk generator.

``GpcGenerator`` is the only object that touches the GPC.  It is created on the
main thread, then used exclusively by the hub's single worker thread.
"""
from __future__ import annotations

from pathlib import Path

from wfc3d.gpc import Kernel
from wfc3d.world import World


class GpcGenerator:
    def __init__(self, tileset, *, kernel_dir: str | Path, device: str | None,
                 build: bool, seed: int, field: str, field_args: dict,
                 attempts: int, lnh_chunks: int):
        self.tileset = tileset
        self.kernel = Kernel(kernel_dir, device=device)
        if build:
            self.kernel.build()
        self.kernel.load()
        self.kernel.init_tileset(tileset)
        # World's cache is exactly the set of chunks currently kept in LNH and
        # its max_chunks is the LNH retention limit (the notebook uses 2000).
        self.world = World(
            self.kernel, tileset, seed=seed, field=field, field_args=field_args,
            max_chunks=lnh_chunks, attempts=attempts,
        )
        self.lnh_limit = int(lnh_chunks)

    def generate(self, coords) -> tuple[bytes, dict]:
        chunk = self.world.generate(tuple(int(c) for c in coords))
        tiles = bytes(chunk.tiles.astype("uint8", copy=False).tobytes())
        return tiles, {"tolerance": int(chunk.tolerance),
                       "attempts": int(chunk.attempts)}

    def reconfigure(self, tileset, *, seed: int, field: str, field_args: dict,
                    attempts: int, lnh_chunks: int) -> None:
        """Apply new world settings: reload the tileset and clear LNH."""
        self.kernel.init_tileset(tileset, clear=True)
        self.tileset = tileset
        self.world = World(
            self.kernel, tileset, seed=seed, field=field, field_args=field_args,
            max_chunks=int(lnh_chunks), attempts=int(attempts),
        )
        self.lnh_limit = int(lnh_chunks)

    def set_lnh_limit(self, lnh_chunks: int) -> None:
        """Change LNH retention in place, evicting oldest chunks if needed."""
        limit = max(1, int(lnh_chunks))
        self.world.max_chunks = limit
        while len(self.world) > limit:
            old, _chunk = self.world._chunks.popitem(last=False)
            self.world.stats["evicted"] += 1
            try:
                self.world.kernel.delete_chunk(*old)
            except Exception:
                pass
        self.lnh_limit = limit

    def lnh_stats(self) -> dict:
        n = len(self.world)
        return {"chunks": n, "limit": self.lnh_limit, "cells": n * 512}

    def close(self) -> None:
        self.kernel.close()
