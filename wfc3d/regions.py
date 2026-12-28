"""E: region-graph macro-structure wrapping the Morton field generator.

Kernel profile: ``regions`` (modules ``layers``, ``morton``, ``regions``).
Output format: ``morton`` (sparse Morton-key voxel layer in structure 6).

The region/chunk adjacency graph carries biome/height/density attributes
(grown and relaxed on the GPC); chunk voxels are a deterministic function of
the interpolated region fields and the existing Morton field presets.
``regions_generate_chunk`` rebuilds the deterministic local region graph in
LNH structures 2..5 for each chunk (region vertices, adjacency edges, raw
attribute index, relaxation buffer), relaxes attributes with two Laplacian
passes and writes the chunk's sparse Morton voxels into structure 6.

Contract expected by the world server:
  MODE, PRESETS, DEFAULT_PRESET, and ``World`` with
  ``__init__(kernel, *, seed=1, mode=MODE, preset=None, solidity=0.3)``,
  ``generate_chunk(coords) -> uint8[16,16,16]``, ``payload(coords) -> bytes``,
  ``last_meta: dict`` (includes ``mode``, ``format``, ``csg_preset``),
  ``clear()``, ``stats()``.
"""
from __future__ import annotations

import numpy as np

MODE = "regions"
PRESETS = ("hills", "caverns")
DEFAULT_PRESET = PRESETS[0]


class World:
    """Kernel wrapper for the region-graph terrain generator."""

    def __init__(self, kernel, *, seed: int = 1, mode: str = MODE,
                 preset: str | None = None, solidity: float = 0.3):
        if preset is None:
            preset = DEFAULT_PRESET
        if preset not in PRESETS:
            raise ValueError(
                f"unknown preset {preset!r} for mode {MODE!r}; expected one of "
                + ", ".join(PRESETS))
        self.kernel = kernel
        self.seed = int(seed)
        self.mode = mode
        self.preset = preset
        self.solidity = float(solidity)
        self.last_meta: dict | None = None

    def _solidity_q(self) -> int:
        return int(round(self.solidity * 1000))

    def generate_chunk(self, coords) -> np.ndarray:
        cx, cy, cz = (int(v) for v in coords)
        status, s0, s1, s2, vox = self.kernel.regions_generate_chunk(
            cx, cy, cz, self.seed, PRESETS.index(self.preset),
            self._solidity_q())
        if int(status) != 0:
            raise RuntimeError(
                f"regions_generate_chunk failed with status {int(status)}")
        vox = np.asarray(vox, dtype=np.uint8).reshape(16, 16, 16)
        self.last_meta = {
            "mode": self.mode,
            "format": "morton",
            "csg_preset": self.preset,
            # stats[0..2]: region vertices built, adjacency edges built,
            # relaxation updates applied over the LNH graph.
            "regions": int(s0),
            "edges": int(s1),
            "relax_updates": int(s2),
            "solid_voxels": int(np.count_nonzero(vox)),
            "stat0": int(s0),
            "stat1": int(s1),
            "stat2": int(s2),
        }
        return vox

    def payload(self, coords) -> bytes:
        vox = self.generate_chunk(coords)
        return np.ascontiguousarray(vox).reshape(-1).tobytes()

    def clear(self):
        return self.kernel.layer_clear(0)

    def stats(self):
        return self.kernel.layer_stats()
