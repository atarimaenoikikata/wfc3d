"""GPC-backed chunk generator.

``GpcGenerator`` is the only object that touches the GPC.  It is created on the
main thread, then used exclusively by the hub's single worker thread.

Modes:
  ``wfc``         existing WFC + optional Python canopy overlay (tiles stored).
  ``hybrid``      WFC + canopy materialised into sparse LNH layers and composed
                  by hardware CSG (4096-byte voxel payloads stored).
  ``primitives``  LNH-only ablation: no WFC and no canopy, integer primitives
                  emitted on the GPC and composed by hardware CSG.
  ``pruned``      ``primitives`` plus the LNH BFS reachability pass: floating
                  debris disconnected from the ground is deleted from FINAL.
"""
from __future__ import annotations

from pathlib import Path

from wfc3d.gpc import Kernel
from wfc3d.layers import LayeredWorld, default_csg_preset
from wfc3d.profiles import PROFILE_MODULES, profile_for
from wfc3d.world import World


class GpcGenerator:
    def __init__(self, tileset, *, kernel_dir: str | Path, device: str | None,
                 build: bool, seed: int, field: str, field_args: dict,
                 attempts: int, lnh_chunks: int, mode: str = "wfc",
                 csg_preset: str | None = None):
        self.profile = profile_for(mode, field)
        self.kernel = Kernel(kernel_dir, device=device, profile=self.profile)
        if build:
            self.kernel.build()
        self.kernel.load()
        self._reset_kernel_state(tileset)
        self._setup(
            tileset, seed=seed, field=field, field_args=field_args,
            attempts=attempts, lnh_chunks=lnh_chunks, mode=mode,
            csg_preset=csg_preset,
        )

    def _setup(self, tileset, *, seed: int, field: str, field_args: dict,
               attempts: int, lnh_chunks: int, mode: str,
               csg_preset: str | None = None) -> None:
        if mode not in ("wfc", "hybrid", "primitives", "pruned"):
            raise ValueError(f"unknown mode {mode!r}")
        self.tileset = tileset
        self.mode = mode
        self.seed = int(seed)
        self.field = field
        self.field_args = dict(field_args)
        self.attempts = int(attempts)
        if csg_preset is None:
            csg_preset = default_csg_preset(mode)
        self.csg_preset = str(csg_preset)
        self.lnh_limit = int(lnh_chunks)
        self._last_layer_meta: dict = {}
        if mode in ("wfc", "hybrid"):
            # World's cache is exactly the set of chunks currently kept in LNH
            # and its max_chunks is the LNH retention limit (the notebook uses
            # 2000).  Hybrid reuses this World so seam constraints persist
            # across independently streamed chunks.
            self.world = World(
                self.kernel, tileset, seed=seed, field=field,
                field_args=field_args, max_chunks=lnh_chunks,
                attempts=attempts,
            )
        else:
            self.world = None
        if mode == "wfc":
            self.layers = None
        else:
            self.layers = LayeredWorld(
                self.kernel, tileset, seed=seed, field=field,
                field_args=field_args, mode=mode,
                max_chunks=lnh_chunks, attempts=attempts,
                csg_preset=csg_preset,
            )
            self.layers.wfc_world = self.world

    def generate(self, coords) -> tuple[bytes, dict]:
        coords = tuple(int(c) for c in coords)
        if self.mode == "wfc":
            chunk = self.world.generate(coords)
            tiles = bytes(chunk.tiles.astype("uint8", copy=False).tobytes())
            return tiles, {"tolerance": int(chunk.tolerance),
                           "attempts": int(chunk.attempts)}
        meta = self.layers.generate_chunk(coords, wfc_world=self.world)
        payload = self.layers.payload(coords)
        self._last_layer_meta = dict(meta)
        return payload, meta

    def _reset_kernel_state(self, tileset) -> None:
        modules = PROFILE_MODULES[self.profile]
        if "wfc" in modules:
            self.kernel.init_tileset(tileset, clear=True)
        if "layers" in modules:
            self.kernel.layer_clear(0)

    def reconfigure(self, tileset, *, seed: int, field: str, field_args: dict,
                    attempts: int, lnh_chunks: int, mode: str = "wfc",
                    csg_preset: str | None = None) -> None:
        """Apply new world settings: reload the tileset and clear LNH.

        If the new mode/field requires a different set of kernel modules, the
        matching kernel image is loaded first.  Settings that keep the same
        module set (seed, solidity, attempts, CSG preset, ...) reuse the
        currently loaded image.
        """
        new_profile = profile_for(mode, field)
        if new_profile != self.profile:
            self.kernel.reload(new_profile)
            self.profile = new_profile
        self._reset_kernel_state(tileset)
        self._setup(
            tileset, seed=seed, field=field, field_args=field_args,
            attempts=attempts, lnh_chunks=lnh_chunks, mode=mode,
            csg_preset=csg_preset,
        )

    def set_lnh_limit(self, lnh_chunks: int) -> None:
        """Change LNH retention in place, evicting oldest chunks if needed."""
        limit = max(1, int(lnh_chunks))
        if self.world is not None:
            self.world.max_chunks = limit
            while len(self.world) > limit:
                old, _chunk = self.world._chunks.popitem(last=False)
                self.world.stats["evicted"] += 1
                try:
                    self.world.kernel.delete_chunk(*old)
                except Exception:
                    pass
        if self.layers is not None:
            self.layers.max_chunks = limit
        self.lnh_limit = limit

    def lnh_stats(self) -> dict:
        if self.mode == "wfc":
            n = len(self.world)
            return {"chunks": n, "limit": self.lnh_limit,
                    "cells": n * 512, "mode": "wfc"}
        n = len(self.world) if self.world is not None else 0
        out = {"chunks": n, "limit": self.lnh_limit, "cells": n * 512,
               "mode": self.mode, "csg_preset": self.csg_preset}
        meta = self._last_layer_meta
        out["layer_records"] = int(meta.get("csg_records", 0))
        out["emit_records"] = int(sum(self.layers.emit_counts.values())
                                  if self.layers is not None else 0)
        out["csg_cycles"] = int(meta.get("csg_cycles", 0))
        out["csg_steps"] = int(len(self.layers.csg_steps)
                               if self.layers is not None else 0)
        if "prune_cycles" in meta:
            out["prune_cycles"] = int(meta.get("prune_cycles", 0))
            out["pruned"] = int(meta.get("pruned", 0))
            out["kept"] = int(meta.get("kept", 0))
        return out

    def close(self) -> None:
        self.kernel.close()
