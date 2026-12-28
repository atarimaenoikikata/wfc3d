"""Thin ctypes wrapper around one GPC (TeraCloud / Leonhard Эйлер).

The kernel (``kernel/``) is a RISC-V program that is loaded into the GPC; this
module builds it, uploads the tileset, and runs the WFC handlers over the
hardware message queues.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .profiles import (
    ABI_VERSION, PROFILE_MODULES, PROFILE_NAMES, modules_from_mask,
)

MAGIC = 0x57464333  # 'WFC3'

# Reply codes of generate_chunk
STATUS_OK = 0
STATUS_CONTRADICTION = 1
STATUS_NO_TILESET = 2
STATUS_BAD_INPUT = 3


class KernelError(RuntimeError):
    pass


def stop_graphdb() -> None:
    """The database service reserves the GPC on space start; free it."""
    try:
        subprocess.run(["graphdb-service", "stop"], check=False, timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        # Local/emulated runs do not have the GPC service helper installed.
        pass


class Kernel:
    """Builds, loads and drives the GPC software kernel."""

    def __init__(self, kernel_dir: str | os.PathLike, *, device: str | None = None,
                 profile: str = "full"):
        if profile not in PROFILE_MODULES:
            raise ValueError(f"unknown kernel profile {profile!r}; available: "
                             + ", ".join(PROFILE_NAMES))
        self.dir = Path(kernel_dir)
        self.profile = profile
        self.swk = self.image_path(profile)
        self.handlers_h = self.dir / "include" / "gpc_handlers.h"
        self.device = device
        self.gpc = None
        self.tileset = None
        self.macro_tileset = None
        self.modules: frozenset[str] | None = None

    def image_path(self, profile: str | None = None) -> Path:
        profile = self.profile if profile is None else profile
        if profile not in PROFILE_MODULES:
            raise ValueError(f"unknown kernel profile {profile!r}; available: "
                             + ", ".join(PROFILE_NAMES))
        return self.dir / "sw-kernel" / f"sw_kernel_{profile}.rawbinary"

    # -- build / load -------------------------------------------------------
    def build(self, clean: bool = False, profile: str | None = None) -> Path:
        if profile is not None and profile not in PROFILE_MODULES:
            raise ValueError(f"unknown kernel profile {profile!r}; available: "
                             + ", ".join(PROFILE_NAMES))
        if clean:
            subprocess.run(["make", "clean"], cwd=self.dir, check=True,
                           stdout=subprocess.DEVNULL)
        if profile is None:
            subprocess.run(["make"], cwd=self.dir, check=True,
                           stdout=subprocess.DEVNULL)
        else:
            subprocess.run(["make", "-C", "sw-kernel-lib"], cwd=self.dir,
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["make", "-C", "sw-kernel", f"PROFILE={profile}"],
                           cwd=self.dir, check=True,
                           stdout=subprocess.DEVNULL)
        image = self.image_path(profile)
        if not image.is_file() or image.stat().st_size == 0:
            raise KernelError(f"build produced no kernel image: {image}")
        return image

    def load(self, profile: str | None = None) -> None:
        from gpc64io.base import GPC

        if profile is not None:
            if profile not in PROFILE_MODULES:
                raise ValueError(f"unknown kernel profile {profile!r}; available: "
                                 + ", ".join(PROFILE_NAMES))
            self.profile = profile
        self.swk = self.image_path(self.profile)
        if not self.swk.is_file() or self.swk.stat().st_size == 0:
            raise KernelError(f"kernel image not found: {self.swk}")
        if self.gpc is not None:
            self.close()
        stop_graphdb()
        self.gpc = GPC() if self.device is None else GPC(device_path=self.device)
        status = self.gpc.load_swk(str(self.swk))
        if status != 0:
            self.close()
            raise KernelError(f"load_swk failed with code {status}")
        self.gpc.def_handlers(str(self.handlers_h))
        self.tileset = None
        self.macro_tileset = None
        self.modules = None
        abi, mask = self.kernel_info()
        if abi != ABI_VERSION:
            self.close()
            raise KernelError(
                f"kernel ABI mismatch: image {self.profile!r} has {abi}, "
                f"host expects {ABI_VERSION}")
        loaded = modules_from_mask(mask)
        required = PROFILE_MODULES[self.profile]
        missing = sorted(required - loaded)
        if missing:
            self.close()
            raise KernelError(
                f"kernel image {self.profile!r} is missing module(s): "
                + ", ".join(missing))
        self.modules = loaded

    def reload(self, profile: str) -> None:
        """Close the device and load a different kernel image profile."""
        self.load(profile)

    def close(self) -> None:
        if self.gpc is not None:
            try:
                self.gpc.close_dev()
            finally:
                self.gpc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- low level helpers --------------------------------------------------
    def _require(self):
        if self.gpc is None:
            raise KernelError("kernel is not loaded")
        return self.gpc

    def _send_words(self, words: Iterable[int]) -> None:
        gpc = self._require()
        # Two's complement for the signed fields (chunk coordinates, y_base).
        arr = np.asarray([int(w) & 0xFFFFFFFFFFFFFFFF for w in words], dtype=np.uint64)
        # The writer thread reads this buffer asynchronously: keep it alive.
        self._tx_buf = bytearray(arr.tobytes())
        writer = gpc.mq_send_buf(self._tx_buf)
        if writer is not None:
            gpc.join(writer)

    def _recv_words(self, n: int) -> np.ndarray:
        gpc = self._require()
        self._rx_buf = bytearray(8 * n)  # must outlive the async reader thread
        thread = gpc.mq_receive_buf(8 * n, self._rx_buf)
        if thread is not None:
            gpc.join(thread)
        return np.frombuffer(bytes(self._rx_buf), dtype=np.uint64)

    def _start(self, handler: str) -> None:
        self._require().start_handler(handler)

    def _finish(self, timeout: float = 600.0) -> None:
        self._require().wait_ready(timeout=timeout)

    def _require_modules(self, *names: str) -> None:
        if self.modules is None:
            raise KernelError("kernel is not loaded")
        missing = [name for name in names if name not in self.modules]
        if missing:
            raise KernelError(
                f"kernel profile {self.profile!r} does not provide module(s): "
                + ", ".join(missing))

    # -- handlers -----------------------------------------------------------
    def kernel_info(self) -> tuple[int, int]:
        """Return (ABI version, compiled module bitmask)."""
        self._start("kernel_info")
        self._send_words([MAGIC])
        self._finish()
        status, abi, mask = (int(v) for v in self._recv_words(3))
        if status != 0:
            raise KernelError(f"kernel_info failed with status {status}")
        return abi, mask

    def ping(self, value: int = 0) -> tuple[int, int]:
        self._start("ping")
        self._send_words([value, 0xBEEF])
        self._finish()
        a, b = self._recv_words(2)
        return int(a), int(b)

    def bench(self, n: int, mode: int) -> tuple[int, int, int]:
        self._start("bench_lnh")
        self._send_words([n, mode])
        self._finish()
        cycles, count, last = self._recv_words(3)
        return int(cycles), int(count), int(last)

    def init_tileset(self, tileset, *, clear: bool = True) -> tuple[int, int, int]:
        """Upload fine tileset (sockets + weights). Returns (status, tiles, cells).

        ``clear=True`` clears LNH structure 1 (both fine and macro domains);
        the macro tileset tables uploaded by :meth:`init_macro_tileset` stay.
        """
        self._require_modules("wfc",)
        self._start("init_tileset")
        self._send_words(tileset.to_words(clear_world=clear))
        self._finish()
        status, n_tiles, cells = self._recv_words(3)
        if int(status) != 0:
            raise KernelError(f"init_tileset failed with status {int(status)}")
        self.tileset = tileset
        return int(status), int(n_tiles), int(cells)

    def init_macro_tileset(self, macro_tileset,
                           allowed_mask: int) -> tuple[int, int]:
        """Upload the macro tileset used by the hierarchical solver.

        ``allowed_mask`` is the fine-compatible macro tile mask (normally
        ``hierarchical.fine_compatible_macro_mask(fine_ts, macro_ts)``).
        Returns (status, n_macro).  The fine tileset must be uploaded
        separately with :meth:`init_tileset`.
        """
        self._require_modules("wfc_hier",)
        n = int(macro_tileset.n)
        n_buckets = int(macro_tileset.priors.shape[0])
        allowed = int(allowed_mask) & ((1 << n) - 1)
        words = [MAGIC, n, n_buckets, allowed]
        # Direction-major tables: compat[d][t], macro_face[d][t] (16-bit).
        words += [int(v) for v in np.asarray(macro_tileset.compat).reshape(-1)]
        words += [int(v) for v in np.asarray(macro_tileset.macro_face).reshape(-1)]
        # Per-tile 8 sub-block density buckets, packed as 8 nibbles:
        # nibble index (sx<<2)|(sy<<1)|sz.
        for t in range(n):
            packed = 0
            row = macro_tileset.sub_buckets[t]
            for i in range(8):
                packed |= int(row[i] & 0xF) << (4 * i)
            words.append(packed)
        # Priors are bucket-major: priors[b][t].
        words += [int(v) for v in np.asarray(macro_tileset.priors).reshape(-1)]
        self._start("init_macro_tileset")
        self._send_words(words)
        self._finish()
        status, n_macro = (int(v) for v in self._recv_words(2))
        if status != 0:
            raise KernelError(f"init_macro_tileset failed with status {status}")
        self.macro_tileset = macro_tileset
        return status, n_macro

    def generate_hier_chunk(self, cx: int, cy: int, cz: int, seed: int,
                            macro_density: np.ndarray, *, attempts: int = 4,
                            timeout: float = 900.0) -> "HierChunkResult":
        """Run hierarchical WFC (macro 4x4x4 then fine 2x2x2) for one chunk.

        ``macro_density`` has 64 target fill fractions indexed by macro cell
        raster ``mx*16 + my*4 + mz`` and is packed as 4 words of 16 4-bit
        buckets.
        """
        self._require_modules("wfc", "wfc_hier")
        words = [MAGIC, cx, cy, cz, seed, attempts]
        words += [int(v) for v in pack_macro_density(macro_density)]
        self._start("generate_hier_chunk")
        self._send_words(words)
        self._finish(timeout=timeout)
        status, tol, attempt, lookups, steps = (int(v) for v in self._recv_words(5))
        packed = self._recv_words(N_CELLS // 8)
        return HierChunkResult(cx, cy, cz, status, tol, attempt, lookups,
                               steps, packed)

    def generate_chunk(self, cx: int, cy: int, cz: int, seed: int,
                       density: np.ndarray, *, attempts: int = 3,
                       timeout: float = 900.0) -> "ChunkResult":
        """Run WFC for one chunk on the GPC.

        ``density`` is the target fill fraction of the 512 cells (0..1); it is
        packed as 4-bit buckets, one nibble per cell.
        """
        self._require_modules("wfc",)
        words = [MAGIC, cx, cy, cz, seed, attempts]
        words += [int(v) for v in pack_density(density)]
        self._start("generate_chunk")
        self._send_words(words)
        self._finish(timeout=timeout)
        status, tol, attempt, lookups, steps = (int(v) for v in self._recv_words(5))
        packed = self._recv_words(N_CELLS // 8)
        return ChunkResult(cx, cy, cz, status, tol, attempt, lookups, steps, packed)

    def get_chunk(self, cx: int, cy: int, cz: int) -> tuple[int, int, np.ndarray]:
        """Read a stored fine chunk back from LNH. Returns (status, found, tiles).

        Fine layer only; macro domains (bit-60 keys in hierarchical builds)
        are not read by this handler.
        """
        self._require_modules("wfc",)
        self._start("get_chunk")
        self._send_words([MAGIC, cx, cy, cz])
        self._finish()
        status, found = (int(v) for v in self._recv_words(2))
        packed = self._recv_words(N_CELLS // 8)
        return status, found, _unpack(packed)

    def delete_chunk(self, cx: int, cy: int, cz: int) -> int:
        """Delete a chunk's stored domains (fine + macro in hier builds)."""
        self._require_modules("wfc",)
        self._start("delete_chunk")
        self._send_words([MAGIC, cx, cy, cz])
        self._finish()
        return int(self._recv_words(1)[0])

    def world_stats(self) -> tuple[int, int, int]:
        """(stored cells, tiles, weight bands).

        ``cells`` is the LNH structure-1 record count; in hierarchical builds
        it includes the macro domains stored alongside the fine layer.
        """
        self._require_modules("wfc",)
        self._start("world_stats")
        self._send_words([MAGIC])
        self._finish()
        cells, tiles, bands = (int(v) for v in self._recv_words(3))
        return cells, tiles, bands

    def seam_domains(self, cx: int, cy: int, cz: int,
                     tol: int = -1) -> tuple[int, np.ndarray]:
        """Debug: initial (seam-constrained) domains of a chunk. Returns (tol, domains)."""
        self._require_modules("wfc",)
        self._start("seam_domains")
        self._send_words([MAGIC, cx, cy, cz, tol])
        self._finish()
        status, used = (int(v) for v in self._recv_words(2))
        if status != 0:
            raise KernelError(f"seam_domains failed with status {status}")
        return used, self._recv_words(N_CELLS)

    def canopy_mask(self, cx: int, cy: int, cz: int, seed: int) -> np.ndarray:
        """Compute deterministic 3D canopy arch/trunk overlay on the GPC.

        Returns 128 uint64 words packing 16x16x16 voxels at 2 bits each:
        0=empty, 1=bark, 2=moss.
        """
        self._require_modules("canopy",)
        self._start("canopy_mask")
        self._send_words([MAGIC, cx, cy, cz, int(seed) & 0xFFFFFFFFFFFFFFFF])
        self._finish()
        status = int(self._recv_words(1)[0])
        if status != 0:
            raise KernelError(f"canopy_mask failed with status {status}")
        return self._recv_words(CANOPY_MASK_WORDS)

    # -- sparse LNH voxel layers (structures 2..7) --------------------------
    def layer_stats(self) -> tuple[int, ...]:
        """Record counts of LNH structures 1..7."""
        self._require_modules("layers",)
        self._start("layer_stats")
        self._send_words([MAGIC])
        self._finish()
        return tuple(int(v) for v in self._recv_words(7))

    def layer_clear(self, struct: int = 0) -> int:
        """Clear one layer (2..7) or all layers (0). Returns status."""
        self._require_modules("layers",)
        self._start("layer_clear")
        self._send_words([MAGIC, int(struct)])
        self._finish()
        return int(self._recv_words(1)[0])

    def layer_emit_wfc(self, cx: int, cy: int, cz: int) -> tuple[int, int]:
        """Materialise the stored WFC chunk into layer BASE (struct 2)."""
        self._require_modules("emit_wfc", "wfc", "layers")
        self._start("layer_emit_wfc")
        self._send_words([MAGIC, cx, cy, cz])
        self._finish()
        status, count = (int(v) for v in self._recv_words(2))
        return status, count

    def layer_emit_canopy(self, cx: int, cy: int, cz: int,
                          seed: int) -> tuple[int, int]:
        """Materialise the canopy overlay into layer DETAIL (struct 5)."""
        self._require_modules("emit_canopy", "canopy", "layers")
        self._start("layer_emit_canopy")
        self._send_words([MAGIC, cx, cy, cz, int(seed) & 0xFFFFFFFFFFFFFFFF])
        self._finish()
        status, count = (int(v) for v in self._recv_words(2))
        return status, count

    def layer_emit_primitives(self, cx: int, cy: int, cz: int,
                              seed: int = 0, preset: int = 0
                              ) -> tuple[int, int, int, int, int]:
        """Emit synthetic integer primitives into layers 2..5.

        ``preset`` selects the CSG geometry preset (0=garden, 1=spires,
        2=caverns, 3=crystals).  Returns
        (status, base, top, carve, detail) record counts.
        """
        self._require_modules("primitives", "layers")
        self._start("layer_emit_primitives")
        self._send_words([MAGIC, cx, cy, cz,
                          int(seed) & 0xFFFFFFFFFFFFFFFF, int(preset)])
        self._finish()
        status, b, t, c, d = (int(v) for v in self._recv_words(5))
        return status, b, t, c, d

    def layer_emit_pruned(self, cx: int, cy: int, cz: int,
                          seed: int = 0, preset: int = 0
                          ) -> tuple[int, int, int, int, int]:
        """Emit pruned-mode candidate geometry into layers 2..5.

        ``preset`` selects the pruned geometry preset (0=lattice, 1=roots,
        2=coral, 3=ruins).  The caller then composes and runs LNH BFS pruning
        on FINAL.  Returns (status, base, top, carve, detail) record counts.
        """
        self._require_modules("primitives", "layers")
        self._start("layer_emit_pruned")
        self._send_words([MAGIC, cx, cy, cz,
                          int(seed) & 0xFFFFFFFFFFFFFFFF, int(preset)])
        self._finish()
        status, b, t, c, d = (int(v) for v in self._recv_words(5))
        return status, b, t, c, d

    def layer_load(self, struct: int, cx: int, cy: int, cz: int,
                   vox: np.ndarray) -> tuple[int, int]:
        """Upload a host-provided (16,16,16) material array into one layer."""
        self._require_modules("layers",)
        arr = np.ascontiguousarray(vox, dtype=np.uint8).reshape(-1)
        if arr.size != CANOPY_MASK_WORDS * 32:
            raise ValueError(f"expected 4096 material bytes, got {arr.size}")
        words = np.frombuffer(arr.tobytes(), dtype="<u8")
        self._start("layer_load")
        self._send_words([MAGIC, int(struct), cx, cy, cz,
                          *[int(w) for w in words]])
        self._finish()
        status, count = (int(v) for v in self._recv_words(2))
        return status, count

    def layer_csg(self, op: int, a: int, b: int, r: int) -> tuple[int, int, int]:
        """Hardware set algebra (0=AND, 1=OR, 2=NOT): R = A op B.

        Returns (status, cycles, records_in_R).
        """
        self._require_modules("layers",)
        self._start("layer_csg")
        self._send_words([MAGIC, int(op), int(a), int(b), int(r)])
        self._finish()
        status, cycles, count = (int(v) for v in self._recv_words(3))
        return status, cycles, count

    def layer_prune(self, struct: int, *, seed_y: int = 2,
                    coords: tuple[int, int, int] | None = None,
                    scratch: int = 7, boundary: bool = False) -> dict:
        """LNH BFS reachability pruning on one layer.

        Keeps voxels reachable (6-connected) from seeds with world ``y <=
        seed_y`` (and optionally from voxels touching a chunk boundary) and
        deletes the rest.  With ``coords`` only that chunk is pruned; without
        it the whole structure is traversed, so components can connect across
        chunk boundaries present in the layer.  ``scratch`` (default struct 7)
        is used as the LNH BFS frontier and is left empty.
        """
        self._require_modules("prune", "layers")
        single = coords is not None
        cx, cy, cz = (int(v) for v in coords) if single else (0, 0, 0)
        flags = (1 if single else 0) | (2 if boundary else 0)
        self._start("layer_prune")
        self._send_words([MAGIC, int(struct), int(scratch), cx, cy, cz,
                          int(seed_y), flags])
        self._finish()
        status = int(self._recv_words(1)[0])
        if status != 0:
            raise KernelError(f"layer_prune failed with status {status}")
        cycles, total, kept, pruned, seeds, searches, inserts = (
            int(v) for v in self._recv_words(7))
        return {"cycles": cycles, "total": total, "kept": kept,
                "pruned": pruned, "seeds": seeds, "searches": searches,
                "inserts": inserts}

    def layer_extract(self, struct: int, cx: int, cy: int, cz: int
                      ) -> tuple[int, int, np.ndarray]:
        """Extract one 16^3 chunk from a layer via ordered LNH traversal."""
        self._require_modules("layers",)
        self._start("layer_extract")
        self._send_words([MAGIC, int(struct), cx, cy, cz])
        self._finish()
        status, found = (int(v) for v in self._recv_words(2))
        if status != 0:
            raise KernelError(f"layer_extract failed with status {status}")
        packed = self._recv_words(CANOPY_MASK_WORDS * 4)
        vox = np.frombuffer(packed.tobytes(), dtype=np.uint8).reshape(
            CHUNK_CELLS * 2, CHUNK_CELLS * 2, CHUNK_CELLS * 2).copy()
        return status, found, vox

    # -- Morton-format world generation (structures 2..7) -------------------
    def morton_emit_chunk(self, cx: int, cy: int, cz: int, seed: int,
                          mode: int, preset: int,
                          solidity_q: int = 300
                          ) -> tuple[int, int, int, int, int]:
        """Emit one Morton-keyed chunk into layers 2..5 (no clear/compose).

        Returns (status, base, top, carve, detail) record counts.
        """
        self._require_modules("morton", "layers")
        self._start("morton_emit_chunk")
        self._send_words([MAGIC, cx, cy, cz,
                          int(seed) & 0xFFFFFFFFFFFFFFFF,
                          int(mode), int(preset), int(solidity_q)])
        self._finish()
        status, b, t, c, d = (int(v) for v in self._recv_words(5))
        return status, b, t, c, d

    def morton_extract_chunk(self, struct: int, cx: int, cy: int, cz: int
                             ) -> tuple[int, int, np.ndarray]:
        """Extract one 16^3 chunk from a Morton-keyed layer."""
        self._require_modules("morton", "layers")
        self._start("morton_extract_chunk")
        self._send_words([MAGIC, int(struct), cx, cy, cz])
        self._finish()
        status, found = (int(v) for v in self._recv_words(2))
        packed = self._recv_words(CANOPY_MASK_WORDS * 4)
        vox = np.frombuffer(packed.tobytes(), dtype=np.uint8).reshape(
            16, 16, 16).copy()
        return status, found, vox

    def morton_generate_chunk(self, cx: int, cy: int, cz: int, seed: int,
                              mode: int, preset: int,
                              solidity_q: int = 300
                              ) -> tuple[int, int, int, int, np.ndarray]:
        """Generate, compose and extract one Morton-format chunk.

        Returns (status, emit_total, final_count, csg_cycles, vox).
        """
        self._require_modules("morton", "layers")
        self._start("morton_generate_chunk")
        self._send_words([MAGIC, cx, cy, cz,
                          int(seed) & 0xFFFFFFFFFFFFFFFF,
                          int(mode), int(preset), int(solidity_q)])
        self._finish()
        status, emit_total, final_count, csg_cycles = (
            int(v) for v in self._recv_words(4))
        packed = self._recv_words(CANOPY_MASK_WORDS * 4)
        vox = np.frombuffer(packed.tobytes(), dtype=np.uint8).reshape(
            16, 16, 16).copy()
        return status, emit_total, final_count, csg_cycles, vox

    # -- Graph-native Morton modes (experimental profiles) ------------------
    def _graph_generate_chunk(self, handler: str, module: str,
                              cx: int, cy: int, cz: int, seed: int,
                              preset: int, solidity_q: int = 300
                              ) -> tuple[int, int, int, int, np.ndarray]:
        """Uniform request/reply for the graph-native Morton generators.

        Request: MAGIC, cx, cy, cz, seed, preset, solidity_q, flags.
        Reply: status, stat0, stat1, stat2, 512 packed voxel words.
        """
        self._require_modules("layers", "morton", module)
        self._start(handler)
        self._send_words([MAGIC, cx, cy, cz,
                          int(seed) & 0xFFFFFFFFFFFFFFFF,
                          int(preset), int(solidity_q), 0])
        self._finish()
        status, s0, s1, s2 = (int(v) for v in self._recv_words(4))
        packed = self._recv_words(CANOPY_MASK_WORDS * 4)
        vox = np.frombuffer(packed.tobytes(), dtype=np.uint8).reshape(
            16, 16, 16).copy()
        return status, s0, s1, s2, vox

    def graph_generate_chunk(self, cx: int, cy: int, cz: int, seed: int,
                             preset: int, solidity_q: int = 300
                             ) -> tuple[int, int, int, int, np.ndarray]:
        """Generate one chunk with the A-minimal graph generator."""
        return self._graph_generate_chunk(
            "graph_generate_chunk", "graph", cx, cy, cz, seed, preset,
            solidity_q)

    def perc_generate_chunk(self, cx: int, cy: int, cz: int, seed: int,
                            preset: int, solidity_q: int = 300
                            ) -> tuple[int, int, int, int, np.ndarray]:
        """Generate one chunk with the percolation graph generator."""
        return self._graph_generate_chunk(
            "perc_generate_chunk", "perc", cx, cy, cz, seed, preset,
            solidity_q)

    def regions_generate_chunk(self, cx: int, cy: int, cz: int, seed: int,
                               preset: int, solidity_q: int = 300
                               ) -> tuple[int, int, int, int, np.ndarray]:
        """Generate one chunk with the region-graph generator."""
        return self._graph_generate_chunk(
            "regions_generate_chunk", "regions", cx, cy, cz, seed, preset,
            solidity_q)


CHUNK_CELLS = 8          # cells per chunk side
N_CELLS = CHUNK_CELLS ** 3
MACRO_CELLS = 64         # 4x4x4 macro cells per chunk
CANOPY_MASK_WORDS = 128  # 16^3 * 2 bits / 64


class ChunkResult:
    """Result of one generate_chunk call."""

    __slots__ = ("cx", "cy", "cz", "status", "tolerance", "attempts",
                 "lookups", "steps", "tiles")

    def __init__(self, cx, cy, cz, status, tolerance, attempts, lookups, steps, packed):
        self.cx, self.cy, self.cz = cx, cy, cz
        self.status = status
        self.tolerance = tolerance
        self.attempts = attempts
        self.lookups = lookups
        self.steps = steps
        self.tiles = _unpack(packed)

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def __repr__(self):
        return (f"ChunkResult(({self.cx},{self.cy},{self.cz}) status={self.status} "
                f"tol={self.tolerance} attempts={self.attempts} "
                f"lookups={self.lookups} steps={self.steps})")


class HierChunkResult(ChunkResult):
    """Result of one generate_hier_chunk call (fine tiles + macro stats)."""

    __slots__ = ()

    def __repr__(self):
        return (f"HierChunkResult(({self.cx},{self.cy},{self.cz}) "
                f"status={self.status} tol={self.tolerance} "
                f"attempts={self.attempts} lookups={self.lookups} "
                f"steps={self.steps})")


def pack_density(density: np.ndarray) -> np.ndarray:
    """(512,) densities in [0,1] -> 8 words of 4-bit buckets (kernel layout)."""
    buckets = np.clip(np.asarray(density, np.float64) * 16.0, 0, 15).astype(np.uint64)
    words = np.zeros(N_CELLS // 16, dtype=np.uint64)
    for i in range(N_CELLS):
        words[i >> 4] |= np.uint64(int(buckets[i]) << ((i & 15) * 4))
    return words


def pack_macro_density(density: np.ndarray) -> np.ndarray:
    """(64,) macro densities in [0,1] -> 4 words of 4-bit buckets."""
    buckets = np.clip(np.asarray(density, np.float64) * 16.0, 0, 15).astype(np.uint64)
    if buckets.shape != (MACRO_CELLS,):
        raise ValueError("macro density must have 64 entries")
    words = np.zeros(MACRO_CELLS // 16, dtype=np.uint64)
    for i in range(MACRO_CELLS):
        words[i >> 4] |= np.uint64(int(buckets[i]) << ((i & 15) * 4))
    return words


def _unpack(packed: np.ndarray) -> np.ndarray:
    """64 words of 8 bytes -> 512 tile ids, indexed x*64 + y*8 + z."""
    return np.frombuffer(np.ascontiguousarray(packed, dtype=np.uint64).tobytes(),
                         dtype=np.uint8)
