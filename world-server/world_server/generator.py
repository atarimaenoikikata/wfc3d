"""GPC-backed chunk generator.

``GpcGenerator`` is the only object that touches the GPC.  It is created on the
main thread, then used exclusively by the hub's single worker thread.

Formats:
  ``chunks``      per-chunk WFC / LNH-layer chunk sources (the existing modes
                  below).
  ``morton``      Morton-keyed LNH worlds: the kernel ``fields``/``csg``
                  generators plus the host-orchestrated ``hierarchical``
                  two-level WFC mode.

Chunk-source modes for the ``chunks`` format:
  ``wfc``         existing WFC + optional Python canopy overlay (tiles stored).
  ``hybrid``      WFC (and optional canopy) materialised into sparse LNH layers
                  and composed by hardware CSG (4096-byte voxel payloads stored).
  ``primitives``  LNH-only ablation: no WFC and no canopy, integer primitives
                  emitted on the GPC and composed by hardware CSG.
  ``pruned``      ``primitives`` plus the LNH BFS reachability pass: floating
                  debris disconnected from the ground is deleted from FINAL.

Modes for the ``morton`` format are ``fields`` and ``csg`` (each with its own
CSG preset list, see ``wfc3d.morton``) and ``hierarchical``: two-level WFC
(4x4x4 macro tiles then macro-constrained 2x2x2 fine tiles) whose fine and
macro domains live in Morton-keyed LNH structure 1; the host converts the
fine tiles to the 4096-byte voxel payload.  All Morton modes produce final
4096-byte voxel payloads directly.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from wfc3d import hierarchical as hier
from wfc3d.gpc import Kernel
from wfc3d.layers import LayeredWorld, default_csg_preset
from wfc3d.profiles import PROFILE_MODULES, profile_for
from wfc3d.world import World, chunk_seed

from .config import WORLD_FORMATS, field_forces_biomes, mode_uses_biomes


class GpcGenerator:
    # Formats served by this generator class; the chunk service swaps to a
    # different generator when the requested format is outside this set.
    FORMATS = ("chunks", "morton")

    def __init__(self, tileset, *, kernel_dir: str | Path, device: str | None,
                 build: bool, seed: int, field: str, field_args: dict,
                 attempts: int, lnh_chunks: int, mode: str = "wfc",
                 csg_preset: str | None = None, format: str = "chunks",
                 preset: str | None = None, canopy: bool = False,
                 biomes: bool = False, use_canopy: bool | None = None):
        if format not in WORLD_FORMATS:
            raise ValueError("format must be one of: " +
                             ", ".join(WORLD_FORMATS))
        if format == "wfc-tileset":
            raise ValueError(
                "wfc-tileset is served by TilesetGalleryGenerator, not "
                "GpcGenerator")
        if format == "chunks" and mode not in (
                "wfc", "hybrid", "primitives", "pruned"):
            raise ValueError(f"unknown mode {mode!r}")
        if use_canopy is not None:
            canopy = use_canopy
        canopy = bool(canopy) or field == "canopy"
        self.format = format
        self.profile = profile_for(mode, field, format=format, canopy=canopy)
        self.kernel = Kernel(kernel_dir, device=device, profile=self.profile)
        if build:
            self.kernel.build()
        self.kernel.load()
        self._macro_cache: dict[str, object] = {}
        self._setup(
            tileset, seed=seed, field=field, field_args=field_args,
            attempts=attempts, lnh_chunks=lnh_chunks, mode=mode,
            csg_preset=csg_preset, format=format, preset=preset,
            canopy=canopy, biomes=biomes,
        )
        self._reset_kernel_state(tileset)

    def _setup(self, tileset, *, seed: int, field: str, field_args: dict,
               attempts: int, lnh_chunks: int, mode: str,
               csg_preset: str | None = None,
               format: str = "chunks",
               preset: str | None = None,
               canopy: bool = False,
               biomes: bool = False) -> None:
        if format not in WORLD_FORMATS:
            raise ValueError("format must be one of: " +
                             ", ".join(WORLD_FORMATS))
        if format == "wfc-tileset":
            raise ValueError(
                "wfc-tileset is served by TilesetGalleryGenerator, not "
                "GpcGenerator")
        self.format = format
        self.preset = None if preset is None else str(preset)
        self.tileset = tileset
        self.seed = int(seed)
        self.field = field
        self.field_args = dict(field_args)
        self.canopy = bool(canopy) or field == "canopy"
        uses_biomes = mode_uses_biomes(format, str(mode))
        self.biomes = uses_biomes and (bool(biomes) or field_forces_biomes(field))
        self.solidity = float(self.field_args.get("solidity", 0.30))
        self.attempts = int(attempts)
        self.lnh_limit = int(lnh_chunks)
        self._last_layer_meta: dict = {}
        self.macro_tileset = None
        self.macro_allowed_mask = 0
        self.graph_world = None
        self._hier_chunks: "OrderedDict[tuple[int,int,int], None]" = OrderedDict()
        if format == "morton":
            from wfc3d import gen_modes, morton
            mode = str(mode)
            if mode == "hierarchical":
                self.mode = mode
                self.csg_preset = (str(csg_preset) if csg_preset is not None
                                   else default_csg_preset(mode))
                self._morton_mode_idx = 0
                self._morton_preset_idx = 0
                self._setup_hier_tileset(tileset)
                self.world = None
                self.layers = None
                self.graph_world = None
                return
            if gen_modes.is_generated_mode(mode):
                if csg_preset is None:
                    csg_preset = gen_modes.default_preset(mode)
                csg_preset = str(csg_preset)
                allowed = tuple(gen_modes.presets_for_mode(mode))
                if csg_preset not in allowed:
                    raise ValueError(
                        f"csg_preset for mode {mode} must be one of: " +
                        ", ".join(allowed))
                self.mode = mode
                self.csg_preset = csg_preset
                self._morton_mode_idx = 0
                self._morton_preset_idx = 0
                self.world = None
                self.layers = None
                self.graph_world = gen_modes.make_world(
                    self.kernel, mode=mode, seed=self.seed,
                    preset=csg_preset, solidity=self.solidity)
                return
            if mode not in morton.MORTON_MODES:
                raise ValueError("mode must be one of: " +
                                 ", ".join(morton.MORTON_MODES) +
                                 ", " + ", ".join(gen_modes.MORTON_MODES) +
                                 ", hierarchical")
            if csg_preset is None:
                csg_preset = morton.default_morton_preset(mode)
            csg_preset = str(csg_preset)
            allowed = tuple(morton.morton_presets_for_mode(mode))
            if csg_preset not in allowed:
                raise ValueError(
                    f"csg_preset for mode {mode} must be one of: " +
                    ", ".join(allowed))
            self.mode = mode
            self.csg_preset = csg_preset
            self._morton_mode_idx = int(morton.mode_index(mode))
            self._morton_preset_idx = int(morton.preset_index(mode, csg_preset))
            self.world = None
            self.layers = None
            self.graph_world = None
            return
        if mode not in ("wfc", "hybrid", "primitives", "pruned"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self._morton_mode_idx = 0
        self._morton_preset_idx = 0
        if csg_preset is None:
            csg_preset = default_csg_preset(mode)
        self.csg_preset = str(csg_preset)
        if mode in ("wfc", "hybrid"):
            # World's cache is exactly the set of chunks currently kept in LNH
            # and its max_chunks is the LNH retention limit (the notebook uses
            # 2000).  Hybrid reuses this World so seam constraints persist
            # across independently streamed chunks.
            self.world = World(
                self.kernel, tileset, seed=seed, field=field,
                field_args=field_args, max_chunks=lnh_chunks,
                attempts=attempts, use_canopy=self.canopy,
                biomes=self.biomes,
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
                csg_preset=csg_preset, use_canopy=self.canopy,
                biomes=self.biomes,
            )
            self.layers.wfc_world = self.world

    def _setup_hier_tileset(self, tileset) -> None:
        if self.preset is not None:
            macro_ts = self._macro_cache.get(self.preset)
            if macro_ts is None:
                _fine_ts, macro_ts = hier.learn_for_preset(self.preset)
                self._macro_cache[self.preset] = macro_ts
        else:
            macro_ts = hier.from_fine_tileset(tileset)
        self.macro_tileset = macro_ts
        self.macro_allowed_mask = hier.fine_compatible_macro_mask(
            tileset, macro_ts)

    def _generate_hier(self, coords) -> tuple[bytes, dict]:
        cx, cy, cz = coords
        density = hier.macro_density(
            self.field, cx, cy, cz, field_args=self.field_args,
            seed=self.seed, biomes=self.biomes)
        result = self.kernel.generate_hier_chunk(
            cx, cy, cz, chunk_seed(self.seed, cx, cy, cz), density,
            attempts=self.attempts,
        )
        if not result.ok:
            raise RuntimeError(
                f"hierarchical WFC found no fill for chunk {coords} "
                f"(status {result.status})")
        vox = hier.fine_tiles_to_voxels(self.tileset, result.tiles)
        payload = np.ascontiguousarray(vox.reshape(-1)).tobytes()
        self._hier_chunks[coords] = None
        self._hier_chunks.move_to_end(coords)
        self._evict_hier_chunks()
        meta = {
            "tolerance": int(result.tolerance),
            "attempts": int(result.attempts),
            "mode": "hierarchical",
        }
        if self.format == "morton":
            meta["format"] = "morton"
        self._last_layer_meta = dict(meta)
        return payload, meta

    def _generate_graph(self, coords) -> tuple[bytes, dict]:
        world = self.graph_world
        if world is None:
            raise RuntimeError(f"graph world for mode {self.mode!r} is missing")
        vox = world.generate_chunk(coords)
        payload = np.ascontiguousarray(vox, dtype=np.uint8).reshape(-1).tobytes()
        last = getattr(world, "last_meta", None)
        last = dict(last) if isinstance(last, dict) else {}
        meta = {
            "mode": self.mode,
            "format": "morton",
            "csg_preset": self.csg_preset,
            **last,
        }
        self._last_layer_meta = dict(meta)
        return payload, meta

    def generate(self, coords) -> tuple[bytes, dict]:
        coords = tuple(int(c) for c in coords)
        if self.format == "morton":
            if self.mode == "hierarchical":
                return self._generate_hier(coords)
            if self.graph_world is not None:
                return self._generate_graph(coords)
            status, emit_total, final_count, csg_cycles, vox = (
                self.kernel.morton_generate_chunk(
                    coords[0], coords[1], coords[2], self.seed,
                    self._morton_mode_idx, self._morton_preset_idx,
                    round(self.solidity * 1000),
                )
            )
            if status:
                raise RuntimeError(f"morton_generate_chunk failed: {status}")
            payload = np.ascontiguousarray(vox).reshape(-1).tobytes()
            meta = {
                "mode": self.mode,
                "format": "morton",
                "csg_preset": self.csg_preset,
                "emit_total": int(emit_total),
                "final_count": int(final_count),
                "csg_cycles": int(csg_cycles),
            }
            self._last_layer_meta = dict(meta)
            return payload, meta
        if self.mode == "wfc":
            chunk = self.world.generate(coords)
            tiles = bytes(chunk.tiles.astype("uint8", copy=False).tobytes())
            return tiles, {"tolerance": int(chunk.tolerance),
                           "attempts": int(chunk.attempts)}
        meta = self.layers.generate_chunk(coords, wfc_world=self.world)
        payload = self.layers.payload(coords)
        self._last_layer_meta = dict(meta)
        return payload, meta

    def _evict_hier_chunks(self) -> None:
        while len(self._hier_chunks) > self.lnh_limit:
            old, _gone = self._hier_chunks.popitem(last=False)
            try:
                self.kernel.delete_chunk(*old)
            except Exception:
                pass

    def _reset_kernel_state(self, tileset, format: str | None = None) -> None:
        modules = PROFILE_MODULES.get(self.profile, frozenset())
        if "wfc" in modules:
            self.kernel.init_tileset(tileset, clear=True)
        if "wfc_hier" in modules and self.macro_tileset is not None:
            self.kernel.init_macro_tileset(
                self.macro_tileset, self.macro_allowed_mask)
        if "layers" in modules:
            self.kernel.layer_clear(0)

    def reconfigure(self, tileset, *, seed: int, field: str, field_args: dict,
                    attempts: int, lnh_chunks: int, mode: str = "wfc",
                    csg_preset: str | None = None,
                    format: str = "chunks",
                    preset: str | None = None,
                    canopy: bool = False,
                    biomes: bool = False,
                    use_canopy: bool | None = None) -> None:
        """Apply new world settings: reload the tileset and clear LNH.

        If the new format/mode/field requires a different set of kernel
        modules, the matching kernel image is loaded first.  Settings that keep
        the same module set (seed, solidity, attempts, CSG preset, preset, ...)
        reuse the currently loaded image.  For ``hierarchical`` mode the macro
        tileset is rebuilt and re-uploaded as well.
        """
        if format not in WORLD_FORMATS:
            raise ValueError("format must be one of: " +
                             ", ".join(WORLD_FORMATS))
        if format == "wfc-tileset":
            raise ValueError(
                "wfc-tileset is served by TilesetGalleryGenerator, not "
                "GpcGenerator")
        if format == "chunks" and mode not in (
                "wfc", "hybrid", "primitives", "pruned"):
            raise ValueError(f"unknown mode {mode!r}")
        if use_canopy is not None:
            canopy = use_canopy
        canopy = bool(canopy) or field == "canopy"
        new_profile = profile_for(mode, field, format=format, canopy=canopy)
        if new_profile != self.profile:
            self.kernel.reload(new_profile)
            self.profile = new_profile
        self._setup(
            tileset, seed=seed, field=field, field_args=field_args,
            attempts=attempts, lnh_chunks=lnh_chunks, mode=mode,
            csg_preset=csg_preset, format=format, preset=preset,
            canopy=canopy, biomes=biomes,
        )
        self._reset_kernel_state(tileset, format=format)

    def set_lnh_limit(self, lnh_chunks: int) -> None:
        """Change LNH retention in place, evicting oldest chunks if needed."""
        limit = max(1, int(lnh_chunks))
        if self.format == "morton" and self.mode != "hierarchical":
            self.lnh_limit = limit
            return
        self.lnh_limit = limit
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
        if self.mode == "hierarchical":
            self._evict_hier_chunks()

    def lnh_stats(self) -> dict:
        if self.mode == "hierarchical":
            n = len(self._hier_chunks)
            out = {"chunks": n, "limit": self.lnh_limit,
                   "cells": n * (512 + 64), "mode": "hierarchical"}
            if self.format == "morton":
                out["format"] = "morton"
            return out
        if self.format == "morton":
            meta = self._last_layer_meta
            if self.graph_world is not None:
                layer_records = meta.get("final_count")
                if layer_records is None:
                    layer_records = 0
                    try:
                        counts = self.graph_world.stats()
                        if len(counts) >= 7:
                            # LNH structures 1..7; FINAL is structure 6.
                            layer_records = int(counts[5])
                    except Exception:
                        layer_records = 0
                out = {
                    "chunks": 0,
                    "limit": self.lnh_limit,
                    "cells": 0,
                    "mode": self.mode,
                    "format": "morton",
                    "csg_preset": self.csg_preset,
                    "layer_records": int(layer_records),
                    "emit_records": int(meta.get(
                        "emit_total", meta.get("stat0", 0))),
                    "csg_cycles": int(meta.get(
                        "csg_cycles", meta.get("stat2", 0))),
                    "csg_steps": 3,
                }
                return out
            return {
                "chunks": 0,
                "limit": self.lnh_limit,
                "cells": 0,
                "mode": "morton",
                "format": "morton",
                "csg_preset": self.csg_preset,
                "layer_records": int(meta.get("final_count", 0)),
                "emit_records": int(meta.get("emit_total", 0)),
                "csg_cycles": int(meta.get("csg_cycles", 0)),
                "csg_steps": 3,
            }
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
