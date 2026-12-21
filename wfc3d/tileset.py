"""2x2x2 pattern tilesets for the 3D Wave Function Collapse generator.

A *cell* of the WFC lattice is a 2x2x2 voxel pattern (a "tile").  The constraint
between two face-adjacent cells only depends on the shared face: the four voxels
of one tile's face must be filled exactly when the four voxels of the other
tile's opposite face are filled.  The constraint is therefore a 4-bit *socket*
comparison, which is what the GPC kernel evaluates.

Each tile also carries a material id per voxel (rendering only) and a fill
fraction (used to steer the collapse towards a target density).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Direction order used everywhere; host and kernel must agree.
PX, NX, PY, NY, PZ, NZ = range(6)
DIRS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

# Voxels of a 2x2x2 pattern are indexed x*4 + y*2 + z.
VOXEL_XYZ = tuple(((i >> 2) & 1, (i >> 1) & 1, i & 1) for i in range(8))
AIR = 0
N_BUCKETS = 16          # density buckets of the prior table
MAGIC = 0x57464333      # 'WFC3', first word of every request

DEFAULT_ENV = {
    "sky": [0.16, 0.21, 0.29],
    "fogNear": 70.0,
    "fogFar": 240.0,
    "drawDistance": 7,
}


def _face_voxels(direction: int) -> tuple[int, ...]:
    axis, value = direction // 2, 1 - (direction % 2)
    return tuple(i for i, xyz in enumerate(VOXEL_XYZ) if xyz[axis] == value)


FACE_VOXELS = tuple(_face_voxels(d) for d in range(6))


def socket(bits: int, direction: int) -> int:
    """4-bit occupancy of the face of ``bits`` that faces ``direction``."""
    s = 0
    for k, v in enumerate(FACE_VOXELS[direction]):
        s |= ((bits >> v) & 1) << k
    return s


@dataclass(frozen=True)
class Tile:
    name: str
    bits: int                        # occupancy bitmask, bit i = voxel i filled
    materials: tuple[int, ...] = ()  # 8 material ids

    def __post_init__(self):
        if not self.materials:
            object.__setattr__(
                self, "materials",
                tuple(1 if (self.bits >> i) & 1 else AIR for i in range(8)))

    @property
    def fill(self) -> int:
        return bin(self.bits).count("1")


def parse(pattern: str, name: str, material: int = 1) -> Tile:
    """Build a tile from an 8-character picture (order x-major, then y, then z).

    ``'#'`` is filled with ``material``, ``'.'`` is air.
    """
    pattern = pattern.replace(" ", "")
    if len(pattern) != 8:
        raise ValueError(f"tile pattern must have 8 cells, got {pattern!r}")
    bits, mats = 0, []
    for i, ch in enumerate(pattern):
        filled = ch not in ".-_0"
        if filled:
            bits |= 1 << i
        mats.append(material if filled else AIR)
    return Tile(name, bits, tuple(mats))


class Tileset:
    """Tiles, their face sockets and the density prior used at collapse time."""

    def __init__(self, tiles, weights=None, *, palette=None,
                 prior_sharpness: float = 4.0, env=None):
        if not 1 <= len(tiles) <= 64:
            raise ValueError("1..64 tiles are supported (a domain is a 64-bit mask)")
        self.tiles = list(tiles)
        self.n = len(self.tiles)
        self.sockets = np.array([[socket(t.bits, d) for d in range(6)]
                                 for t in self.tiles], dtype=np.uint8)
        base = np.ones(self.n) if weights is None else np.asarray(weights, np.float64)
        self.base_weights = np.maximum(base, 1e-6)
        self.prior_sharpness = float(prior_sharpness)
        self.palette = palette if palette is not None else default_palette()
        self.env = dict(env) if env is not None else dict(DEFAULT_ENV)
        self.compat = self._compile_compat()
        self.priors = self._compile_priors()

    # -- constraints -------------------------------------------------------
    def _compile_compat(self) -> np.ndarray:
        """compat[d][t] = mask of tiles allowed at direction d from tile t."""
        compat = np.zeros((6, self.n), dtype=np.uint64)
        for d in range(6):
            opp = d ^ 1
            for t in range(self.n):
                want = self.sockets[t, d]
                m = 0
                for u in range(self.n):
                    if self.sockets[u, opp] == want:
                        m |= 1 << u
                compat[d, t] = m
        return compat

    def _compile_priors(self) -> np.ndarray:
        """priors[b][t]: integer weight of tile t for density bucket b.

        The collapse is steered by a target fill fraction p: tiles whose fill
        fraction is close to p are preferred, with a Gaussian preference
        ``exp(-sharpness * |fill - p|)``.  A table computed on the host keeps
        the kernel arithmetic integral (no FPU on the GPC).
        """
        fill = np.array([t.fill / 8.0 for t in self.tiles])
        table = np.zeros((N_BUCKETS, self.n), dtype=np.uint64)
        for b in range(N_BUCKETS):
            p = (b + 0.5) / N_BUCKETS
            lik = np.exp(-self.prior_sharpness * np.abs(fill - p))
            w = self.base_weights * lik
            table[b] = np.maximum(np.round(w / w.max() * 65535.0).astype(np.int64), 1)
        return table

    def full_mask(self) -> int:
        return (1 << self.n) - 1

    def tile_materials(self) -> np.ndarray:
        return np.stack([t.materials for t in self.tiles]).astype(np.uint8)

    # -- wire format -------------------------------------------------------
    def to_words(self, *, clear_world: bool = True) -> np.ndarray:
        """Serialise for the kernel: compat, sockets, priors, tile materials."""
        words = [MAGIC, self.n, self.priors.shape[0], 1 if clear_world else 0]
        words += [int(v) for v in self.compat.reshape(-1)]
        words += [int(v) for v in self.sockets.reshape(-1)]
        words += [int(v) for v in self.priors.reshape(-1)]
        # One word per tile: 8 material ids packed little-endian.  The kernel
        # needs them to materialise WFC tiles into sparse LNH voxel layers.
        mats = self.tile_materials()
        for t in range(self.n):
            word = 0
            for i in range(8):
                word |= int(mats[t, i] & 0xFF) << (8 * i)
            words.append(word)
        return np.asarray(words, dtype=np.uint64)

    def describe(self) -> str:
        lines = [f"tileset: {self.n} tiles, {self.priors.shape[0]} density buckets"]
        for i, t in enumerate(self.tiles):
            lines.append(f"  [{i:2d}] {t.name:12s} bits={t.bits:08b} "
                         f"fill={t.fill}/8 socket={''.join(f'{s:x}' for s in self.sockets[i])}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Learning a tileset from a sample volume ("overlapping" WFC, N = 2)
# ---------------------------------------------------------------------------

def sample_patterns(sample: np.ndarray) -> dict[tuple, int]:
    """Occurrence count of every 2x2x2 pattern of ``sample`` (periodic borders).

    The key is ``(bits, materials)``: identical occupancy with different
    materials gives visually different tiles, so they stay distinct.
    """
    n = sample.shape[0]
    offs = [(a, b, c) for a in range(2) for b in range(2) for c in range(2)]
    counts: dict[tuple, int] = {}
    for x in range(n):
        for y in range(n):
            for z in range(n):
                bits, mats = 0, []
                for i, (dx, dy, dz) in enumerate(offs):
                    m = int(sample[(x + dx) % n, (y + dy) % n, (z + dz) % n])
                    if m:
                        bits |= 1 << i
                    mats.append(m)
                key = (bits, tuple(mats))
                counts[key] = counts.get(key, 0) + 1
    return counts


def from_sample(sample: np.ndarray, *, limit: int = 62, trivial_weight: float = 0.02,
                palette=None, prior_sharpness: float = 4.0, env=None,
                quota_materials=None, weight_adjust=None) -> "Tileset":
    """Tileset learned from a sample volume.

    The most frequent patterns of the sample become the tiles.  The two trivial
    patterns (all air / all solid) are *excluded* from that ranking and added
    back with a small weight: they are compatible with everything, so at a
    realistic weight they would win every collapse and the output would be a
    single block of air or stone.

    ``quota_materials`` reserves slots for patterns containing specific
    materials (e.g. bark in the grove preset) before filling the rest by
    frequency.  ``weight_adjust(tile, count)`` can rescale the base weights so
    the density prior can cleanly separate sparse structures from solid ground.
    """
    counts = sample_patterns(sample)
    eligible = [(k, v) for k, v in counts.items() if k[0] not in (0, 0xFF)]
    eligible.sort(key=lambda kv: -kv[1])
    if quota_materials:
        selected, seen = [], set()
        for material, quota in quota_materials.items():
            have = 0
            for k, v in eligible:
                if k in seen or material not in k[1]:
                    continue
                selected.append((k, v))
                seen.add(k)
                have += 1
                if have >= quota:
                    break
        for k, v in eligible:
            if len(selected) >= limit:
                break
            if k not in seen:
                selected.append((k, v))
                seen.add(k)
        ranked = selected[:limit]
    else:
        ranked = eligible[:limit]
    ranked.sort(key=lambda kv: -kv[1])
    tiles = []
    weights = []
    for i, ((bits, mats), c) in enumerate(ranked):
        tile = Tile(f"p{i}", bits, mats)
        weight = float(c)
        if weight_adjust is not None:
            weight = float(weight_adjust(tile, c))
        tiles.append(tile)
        weights.append(weight)
    mean = sum(weights) / max(len(weights), 1)
    for name, bits, mats in (("air", 0, (0,) * 8), ("solid", 0xFF, (1,) * 8)):
        if (bits, mats) in counts:
            tile = Tile(name, bits, mats)
            w = max(1.0, mean * trivial_weight)
            if weight_adjust is not None:
                w = float(weight_adjust(tile, w))
            tiles.append(tile)
            weights.append(w)
    return Tileset(tiles, np.array(weights, np.float64), palette=palette,
                   prior_sharpness=prior_sharpness, env=env)


def get(name: str, **kw) -> Tileset:
    """Instantiate a preset tileset by name (see :mod:`wfc3d.samples`)."""
    from . import samples as _samples
    try:
        builder = _samples.SAMPLE_BUILDERS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; "
                       f"available: {', '.join(sorted(_samples.SAMPLE_BUILDERS))}") from None
    options = dict(getattr(_samples, "PRESET_OPTIONS", {}).get(name, {}))
    # Sample-shape options and tileset-curation options are both accepted as
    # keyword arguments to get(); the former go to the builder.
    sample_keys = {"n", "lattice", "seed", "threshold", "slope", "octaves",
                   "radius", "flatten", "surface", "relief", "ridge", "width",
                   "ground", "branch"}
    sample_kw = {k: options.pop(k) for k in list(options) if k in sample_keys}
    sample_kw.update(kw)
    return from_sample(builder(**sample_kw), **options)


def default_palette() -> dict[int, tuple[int, int, int]]:
    """material id -> RGB.  The JS renderer uses the same table."""
    return {
        0: (0, 0, 0),
        1: (108, 108, 116),    # stone
        2: (140, 108, 76),     # dirt
        3: (104, 152, 84),     # grass
        4: (170, 170, 178),    # chalk
        5: (92, 122, 168),     # cold rock
        6: (188, 148, 96),     # sand
        7: (38, 56, 68),       # bark
        8: (54, 112, 78),      # leaf / mossy green
    }
