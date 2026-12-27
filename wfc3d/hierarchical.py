"""CPU-only two-level hierarchical WFC reference prototype.

Layout
------

A 16x16x16 voxel chunk is solved at two scales:

* **macro** cells are 4x4x4 voxels: 4x4x4 = 64 macro cells per chunk;
* **fine** cells are the existing 2x2x2 voxel tiles: 8x8x8 = 512 fine cells
  per chunk.

The macro level picks a 4x4x4 occupancy pattern per macro cell.  Each macro
face is a 16-bit socket split into four 4-bit quadrants, so the face socket of
every one of the eight 2x2x2 fine sub-blocks maps directly onto one quadrant of
the macro face.  The fine level then solves the usual 2x2x2 WFC constrained by
those macro boundary sockets and by macro-derived density buckets.

Storage keys (Morton / LNH-ready)
---------------------------------

All world dictionaries are keyed by the existing 60-bit Morton voxel key space
from :mod:`wfc3d.morton` (20 bits per axis, biased by ``MORTON_BIAS``):

* a fine cell at world cell coordinate ``(wx, wy, wz)`` (minimum voxel
  ``(2*wx, 2*wy, 2*wz)``) is keyed by ``morton.voxel_key(2*wx, 2*wy, 2*wz)``;
* a macro cell at world macro coordinate ``(mx, my, mz)`` (minimum voxel
  ``(4*mx, 4*my, 4*mz)``) is keyed by ``morton.voxel_key(4*mx, 4*my, 4*mz)``;
* one 16x16x16 voxel chunk still occupies the contiguous Morton key interval
  ``[morton.chunk_base(cx, cy, cz), morton.chunk_base(cx, cy, cz) + 0x1000)``.
  It contains 512 fine keys (voxel keys with all three coordinates even) and
  64 macro keys (all three coordinates multiples of 4).  Macro keys are a
  subset of the fine key values (a multiple-of-4 voxel key is also an
  even-voxel key); the separate ``macro_world`` and ``fine_world`` maps
  disambiguate them, and both live in the same LNH/Morton key space.

World values are 64-bit tile-domain masks.  After a successful solve the
stored domain is the singleton ``1 << tile_id``, matching the existing fine
kernel world format.

Algorithm / retry ladder
------------------------

The macro solver mirrors :mod:`wfc3d.reference` (same 64-bit LCG, MRV with
random tie-break, integer density-bucket priors).  Because macro sockets are
16 bits, seam compatibility with a stored neighbour is computed from
``popcount(macro_face[dir][t] ^ macro_face[dir^1][u]) <= tol`` instead of a
precomputed socket table (results are cached per attempt).  Macro tolerance
ladder: ``(-1, 4, 8, 16)`` where 16 means "ignore the neighbour"; ``-1`` picks
the smallest satisfiable tolerance per boundary cell.

Before solving, the macro domain is restricted to
``fine_compatible_macro_mask(ts, mts)``: macro tiles whose eight 2x2x2
sub-cells admit at least one fine-tile filling respecting the three outer
macro-boundary sockets per sub-cell and exact fine adjacency among the eight
sub-cells (checked once per pair with propagation + small backtracking).  This
is a host-precomputed 64-bit mask; the kernel can receive it alongside the
macro tileset.

The fine solver reuses the existing 4-bit socket tables and the exact fine
``Tileset`` compat/priors/RNG/MRV logic from :mod:`wfc3d.reference`, adding
the macro boundary-domain intersection and macro sub-block density buckets.
Fine tolerance ladder is the existing ``(-1, 2, 4)``.

``generate_chunk`` retries the pair deterministically for
``outer = 0 .. max_attempts-1``::

    base  = (seed + outer * 0x9E3779B97F4A7C15) & M64
    macro_seed = base ^ 0xD1B54A32D192ED03
    fine_seed  = base ^ 0x94D049BB133111EB

For each outer attempt the macro solver runs its full ladder with
``max_attempts=1`` per level, then (if it succeeded) the fine solver runs its
full ladder with ``max_attempts=1`` per level.  Macro/fine worlds are updated
only after both levels succeed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import density as dn
from . import morton
from . import reference as rf
from .reference import Rng, UNSET, _pick, allowed_mask
from .samples import PRESET_OPTIONS, make_sample
from .tileset import (
    DIRS, NX, NY, NZ, PX, PY, PZ, Tileset, get as get_fine_tileset,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

M64 = (1 << 64) - 1
MACRO_CH = 4                    # macro cells per chunk side
MNC = MACRO_CH ** 3             # 64 macro cells per chunk
MACRO_VOXELS = 64               # voxels per macro cell (4x4x4)
MACRO_CELL_VOX = 4
MACRO_BITS_SOLID = (1 << 64) - 1

FINE_CH = 8                     # fine cells per chunk side
FNC = FINE_CH ** 3              # 512 fine cells per chunk
FINE_CELL_VOX = 2
CHUNK_VOX = 16
CHUNK_VOXELS = CHUNK_VOX ** 3

MACRO_MAX_TOL = 16              # 16-bit macro sockets: tol 16 = ignore neighbour
MACRO_LADDER = (-1, 4, 8, 16)
FINE_LADDER = (-1, 2, 4)

ATTEMPT_STRIDE = 0x9E3779B97F4A7C15
MACRO_SEED_SALT = 0xD1B54A32D192ED03
FINE_SEED_SALT = 0x94D049BB133111EB

FAILED_FINE = np.full(FNC, UNSET, dtype=np.uint8)
FAILED_MACRO = np.full(MNC, UNSET, dtype=np.uint8)

# Voxel index of a macro cell: x*16 + y*4 + z.
MACRO_VOXEL_XYZ = tuple(
    ((i >> 4) & 3, (i >> 2) & 3, i & 3) for i in range(MACRO_VOXELS))
MACRO_COORDS = [(i >> 4, (i >> 2) & 3, i & 3) for i in range(MNC)]
MACRO_NEIGHBOUR = [
    [(x + dx) * 16 + (y + dy) * 4 + (z + dz)
     if 0 <= x + dx < MACRO_CH and 0 <= y + dy < MACRO_CH
     and 0 <= z + dz < MACRO_CH else -1
     for dx, dy, dz in DIRS]
    for (x, y, z) in MACRO_COORDS]


def macro_idx_of(x: int, y: int, z: int) -> int:
    return (int(x) << 4) | (int(y) << 2) | int(z)


def fine_idx_of(x: int, y: int, z: int) -> int:
    return (int(x) << 6) | (int(y) << 3) | int(z)


# ---------------------------------------------------------------------------
# Morton key helpers (fine/macro cell keys, chunk ranges, decoding)
# ---------------------------------------------------------------------------

def fine_cell_key(wx: int, wy: int, wz: int) -> int:
    """Morton key of the fine cell at world cell coordinate ``(wx,wy,wz)``."""
    return morton.voxel_key(int(wx) * 2, int(wy) * 2, int(wz) * 2)


def macro_cell_key(mx: int, my: int, mz: int) -> int:
    """Morton key of the macro cell at world macro coordinate ``(mx,my,mz)``."""
    return morton.voxel_key(int(mx) * 4, int(my) * 4, int(mz) * 4)


def fine_cell_key_local(cx: int, cy: int, cz: int,
                        x: int, y: int, z: int) -> int:
    """Morton key of chunk-local fine cell ``(x,y,z)`` in ``(cx,cy,cz)``."""
    if not (0 <= x < FINE_CH and 0 <= y < FINE_CH and 0 <= z < FINE_CH):
        raise ValueError("fine cell local coords must be in [0, 8)")
    return fine_cell_key(cx * FINE_CH + x, cy * FINE_CH + y,
                         cz * FINE_CH + z)


def macro_cell_key_local(cx: int, cy: int, cz: int,
                         mx: int, my: int, mz: int) -> int:
    """Morton key of chunk-local macro cell ``(mx,my,mz)`` in ``(cx,cy,cz)``."""
    if not (0 <= mx < MACRO_CH and 0 <= my < MACRO_CH and 0 <= mz < MACRO_CH):
        raise ValueError("macro cell local coords must be in [0, 4)")
    return macro_cell_key(cx * MACRO_CH + mx, cy * MACRO_CH + my,
                          cz * MACRO_CH + mz)


def chunk_key_range(cx: int, cy: int, cz: int) -> tuple[int, int]:
    """Contiguous Morton key range ``[base, base + 0x1000)`` of a chunk."""
    return morton.chunk_range(int(cx), int(cy), int(cz))


def in_chunk_range(key: int, cx: int, cy: int, cz: int) -> bool:
    base, end = chunk_key_range(cx, cy, cz)
    return base <= int(key) < end


def keys_in_chunk_range(keys, cx: int, cy: int, cz: int) -> list[int]:
    """Filter an iterable of Morton keys to those inside chunk ``(cx,cy,cz)``."""
    base, end = chunk_key_range(cx, cy, cz)
    return [int(k) for k in keys if base <= int(k) < end]


def chunk_entries(world: dict, cx: int, cy: int, cz: int) -> dict:
    """World-dict entries whose Morton key lies in chunk ``(cx,cy,cz)``."""
    base, end = chunk_key_range(cx, cy, cz)
    return {int(k): v for k, v in world.items() if base <= int(k) < end}


def decode_fine_cell_key(key: int) -> tuple[int, int, int]:
    """Decode a fine Morton key to world cell coords ``(wx,wy,wz)``."""
    vx, vy, vz = morton.decode_voxel_key(int(key))
    if (vx & 1) or (vy & 1) or (vz & 1):
        raise ValueError(f"key {int(key)} is not a fine cell key (odd voxel)")
    return vx // 2, vy // 2, vz // 2


def decode_macro_cell_key(key: int) -> tuple[int, int, int]:
    """Decode a macro Morton key to world macro coords ``(mx,my,mz)``."""
    vx, vy, vz = morton.decode_voxel_key(int(key))
    if (vx % 4) or (vy % 4) or (vz % 4):
        raise ValueError(f"key {int(key)} is not a macro cell key (not /4)")
    return vx // 4, vy // 4, vz // 4


def decode_fine_cell_local(key: int, cx: int, cy: int, cz: int
                           ) -> tuple[int, int, int]:
    """Decode a key in chunk ``(cx,cy,cz)`` to chunk-local fine coords."""
    base, end = chunk_key_range(cx, cy, cz)
    if not (base <= int(key) < end):
        raise ValueError(f"key {int(key)} is outside chunk {(cx, cy, cz)}")
    lx, ly, lz = morton.unmorton_local(int(key) - base)
    if (lx & 1) or (ly & 1) or (lz & 1):
        raise ValueError(f"key {int(key)} is not a fine cell key")
    return lx // 2, ly // 2, lz // 2


def decode_macro_cell_local(key: int, cx: int, cy: int, cz: int
                            ) -> tuple[int, int, int]:
    """Decode a key in chunk ``(cx,cy,cz)`` to chunk-local macro coords."""
    base, end = chunk_key_range(cx, cy, cz)
    if not (base <= int(key) < end):
        raise ValueError(f"key {int(key)} is outside chunk {(cx, cy, cz)}")
    lx, ly, lz = morton.unmorton_local(int(key) - base)
    if (lx % 4) or (ly % 4) or (lz % 4):
        raise ValueError(f"key {int(key)} is not a macro cell key")
    return lx // 4, ly // 4, lz // 4


def fine_chunk_keys(cx: int, cy: int, cz: int) -> list[int]:
    """The 512 fine-cell Morton keys of chunk ``(cx,cy,cz)`` in cell order."""
    return [fine_cell_key_local(cx, cy, cz, x, y, z)
            for (x, y, z) in rf.COORDS]


def macro_chunk_keys(cx: int, cy: int, cz: int) -> list[int]:
    """The 64 macro-cell Morton keys of chunk ``(cx,cy,cz)`` in cell order."""
    return [macro_cell_key_local(cx, cy, cz, mx, my, mz)
            for (mx, my, mz) in MACRO_COORDS]


# ---------------------------------------------------------------------------
# Macro sockets / patterns / tileset
# ---------------------------------------------------------------------------

def macro_socket(bits: int, direction: int) -> int:
    """16-bit occupancy of the 4x4 face of a 4x4x4 pattern.

    Face bit layout (per direction, quadrant ``q`` occupies bits 4*q..4*q+3):

    * x faces: ``q = sy*2 + sz``, fine bits ``ly*2 + lz``
    * y faces: ``q = sx*2 + sz``, fine bits ``lx*2 + lz``
    * z faces: ``q = sx*2 + sy``, fine bits ``lx*2 + ly``

    where ``y=2*sy+ly``, etc.  This is exactly the fine 2x2x2 socket order
    inside every quadrant.
    """
    bits = int(bits)
    axis = direction // 2
    value = (MACRO_CH - 1) if direction % 2 == 0 else 0
    s = 0
    for q in range(4):
        for k in range(4):
            if axis == 0:
                sy, sz = q >> 1, q & 1
                ly, lz = k >> 1, k & 1
                x, y, z = value, 2 * sy + ly, 2 * sz + lz
            elif axis == 1:
                sx, sz = q >> 1, q & 1
                lx, lz = k >> 1, k & 1
                x, y, z = 2 * sx + lx, value, 2 * sz + lz
            else:
                sx, sy = q >> 1, q & 1
                lx, ly = k >> 1, k & 1
                x, y, z = 2 * sx + lx, 2 * sy + ly, value
            if (bits >> (x * 16 + y * 4 + z)) & 1:
                s |= 1 << (4 * q + k)
    return s


def boundary_socket(face16: int, sx: int, sy: int, sz: int,
                    direction: int) -> int:
    """4-bit fine boundary socket from a 16-bit macro face socket."""
    axis = direction // 2
    if axis == 0:
        q = (sy << 1) | sz
    elif axis == 1:
        q = (sx << 1) | sz
    else:
        q = (sx << 1) | sy
    return (int(face16) >> (4 * q)) & 0xF


def macro_subblock_bits(bits: int, sx: int, sy: int, sz: int) -> int:
    """8-bit occupancy of fine sub-block ``(sx,sy,sz)`` in fine bit order."""
    bits = int(bits)
    out = 0
    for lx in (0, 1):
        for ly in (0, 1):
            for lz in (0, 1):
                x = 2 * sx + lx
                y = 2 * sy + ly
                z = 2 * sz + lz
                if (bits >> (x * 16 + y * 4 + z)) & 1:
                    out |= 1 << (lx * 4 + ly * 2 + lz)
    return out


@dataclass(frozen=True)
class MacroTile:
    name: str
    bits: int
    materials: tuple[int, ...] = ()

    def __post_init__(self):
        bits = int(self.bits)
        if not (0 <= bits <= MACRO_BITS_SOLID):
            raise ValueError("macro tile bits must fit in 64 bits")
        object.__setattr__(self, "bits", bits)
        if not self.materials:
            object.__setattr__(
                self, "materials",
                tuple(1 if (bits >> i) & 1 else 0 for i in range(64)))
        else:
            mats = tuple(int(v) & 0xFF for v in self.materials)
            if len(mats) != 64:
                raise ValueError("macro tile materials must have 64 entries")
            object.__setattr__(self, "materials", mats)

    @property
    def fill(self) -> int:
        return self.bits.bit_count()


class MacroTileset:
    """Macro tiles, 16-bit face sockets, compatibility and density priors."""

    def __init__(self, tiles, weights=None, *, prior_sharpness: float = 4.0):
        if not 1 <= len(tiles) <= 64:
            raise ValueError("1..64 macro tiles are supported")
        self.tiles = list(tiles)
        self.n = len(self.tiles)
        # Direction-major, matching ``macro_face[d][tile]`` in the spec.
        self.macro_face = np.array(
            [[macro_socket(t.bits, d) for t in self.tiles] for d in range(6)],
            dtype=np.uint16)
        self.face = self.macro_face
        self.sockets = self.macro_face.T            # tile-major convenience
        base = np.ones(self.n) if weights is None else np.asarray(weights, np.float64)
        self.base_weights = np.maximum(base, 1e-6)
        self.prior_sharpness = float(prior_sharpness)
        self.compat = self._compile_compat()
        self.priors = self._compile_priors()
        self.sub_buckets = self._compile_sub_buckets()

    def _compile_compat(self) -> np.ndarray:
        """compat[d][t] = mask of macro tiles allowed at direction d from t."""
        compat = np.zeros((6, self.n), dtype=np.uint64)
        for d in range(6):
            opp = d ^ 1
            for t in range(self.n):
                want = int(self.macro_face[d, t])
                m = 0
                for u in range(self.n):
                    if int(self.macro_face[opp, u]) == want:
                        m |= 1 << u
                compat[d, t] = m
        return compat

    def _compile_priors(self) -> np.ndarray:
        """priors[b][t]: integer weight of macro tile t for density bucket b."""
        fill = np.array([t.fill / 64.0 for t in self.tiles])
        table = np.zeros((16, self.n), dtype=np.uint64)
        for b in range(16):
            p = (b + 0.5) / 16.0
            lik = np.exp(-self.prior_sharpness * np.abs(fill - p))
            w = self.base_weights * lik
            table[b] = np.maximum(
                np.round(w / w.max() * 65535.0).astype(np.int64), 1)
        return table

    def _compile_sub_buckets(self) -> list[tuple[int, ...]]:
        """8 density buckets per tile, ordered ``(sx<<2)|(sy<<1)|sz``.

        Sub-block solid count ``k`` in 0..8 maps to
        ``min(15, round(k / 8 * 16))`` = 0,2,4,6,8,10,12,14,15.
        """
        out = []
        for tile in self.tiles:
            row = []
            for sx in (0, 1):
                for sy in (0, 1):
                    for sz in (0, 1):
                        k = macro_subblock_bits(tile.bits, sx, sy, sz).bit_count()
                        row.append(min(15, int(round(k / 8.0 * 16.0))))
            out.append(tuple(row))
        return out

    def boundary_socket(self, tile: int, sx: int, sy: int, sz: int,
                        direction: int) -> int:
        """4-bit boundary socket of fine sub-cell ``(sx,sy,sz)`` of ``tile``."""
        return boundary_socket(int(self.macro_face[direction, int(tile)]),
                               sx, sy, sz, direction)

    def full_mask(self) -> int:
        return (1 << self.n) - 1

    def tile_materials(self) -> np.ndarray:
        return np.stack([t.materials for t in self.tiles]).astype(np.uint8)

    @classmethod
    def from_sample(cls, sample: np.ndarray, **kw) -> "MacroTileset":
        return from_sample(sample, **kw)

    @classmethod
    def from_fine_tileset(cls, ts: Tileset, **kw) -> "MacroTileset":
        return from_fine_tileset(ts, **kw)

    def describe(self) -> str:
        lines = [f"macro tileset: {self.n} tiles, {self.priors.shape[0]} buckets"]
        for i, t in enumerate(self.tiles):
            faces = "".join(f"{int(self.macro_face[d, i]):04x}" for d in range(6))
            lines.append(f"  [{i:2d}] {t.name:12s} fill={t.fill:2d}/64 face={faces}")
        return "\n".join(lines)


def _scan_macro_patterns(sample: np.ndarray):
    sample = np.asarray(sample)
    if sample.ndim != 3 or len(set(sample.shape)) != 1:
        raise ValueError("sample must be a cubic 3D volume")
    n = sample.shape[0]
    occ = sample != 0
    bits_vol = np.zeros((n, n, n), dtype=np.uint64)
    for i, (dx, dy, dz) in enumerate(MACRO_VOXEL_XYZ):
        rolled = np.roll(occ, shift=(-dx, -dy, -dz), axis=(0, 1, 2))
        bits_vol |= rolled.astype(np.uint64) << np.uint64(i)
    vals, first, counts = np.unique(bits_vol.reshape(-1),
                                    return_index=True, return_counts=True)
    count_map = {int(v): int(c) for v, c in zip(vals, counts)}
    first_map = {int(v): int(f) for v, f in zip(vals, first)}
    return count_map, first_map, n


def sample_macro_patterns(sample: np.ndarray) -> dict[int, int]:
    """Occurrence count of every 4x4x4 occupancy pattern (periodic borders)."""
    counts, _first, _n = _scan_macro_patterns(sample)
    return counts


def _macro_materials_at(sample: np.ndarray, flat_index: int, n: int
                        ) -> tuple[int, ...]:
    x = flat_index // (n * n)
    rem = flat_index % (n * n)
    y = rem // n
    z = rem % n
    return tuple(
        int(sample[(x + dx) % n, (y + dy) % n, (z + dz) % n])
        for dx, dy, dz in MACRO_VOXEL_XYZ)


def from_sample(sample: np.ndarray, *, limit: int = 62,
                trivial_weight: float = 0.02, prior_sharpness: float = 4.0,
                weight_adjust=None) -> MacroTileset:
    """Learn a macro tileset from all 4x4x4 periodic windows of ``sample``.

    Patterns are keyed by occupancy bits (materials are taken from the first
    occurrence in raster order).  The top ``limit`` non-trivial patterns are
    sorted by ``(-count, bits)`` for deterministic ties; all-air and all-solid
    are added with the same low weight convention as ``tileset.from_sample``
    when present in the sample.
    """
    counts, first, n = _scan_macro_patterns(sample)
    trivial = (0, MACRO_BITS_SOLID)
    eligible = [(bits, c) for bits, c in counts.items() if bits not in trivial]
    eligible.sort(key=lambda kv: (-kv[1], kv[0]))
    ranked = eligible[:limit]
    tiles: list[MacroTile] = []
    weights: list[float] = []
    for i, (bits, c) in enumerate(ranked):
        mats = _macro_materials_at(sample, first[bits], n)
        tile = MacroTile(f"p{i}", bits, mats)
        w = float(c)
        if weight_adjust is not None:
            w = float(weight_adjust(tile, c))
        tiles.append(tile)
        weights.append(w)
    mean = sum(weights) / max(len(weights), 1)
    for name, bits in (("air", 0), ("solid", MACRO_BITS_SOLID)):
        if bits not in counts:
            continue
        mats = (0,) * 64 if bits == 0 else (1,) * 64
        tile = MacroTile(name, bits, mats)
        w = max(1.0, mean * trivial_weight)
        if weight_adjust is not None:
            w = float(weight_adjust(tile, w))
        tiles.append(tile)
        weights.append(w)
    return MacroTileset(tiles, np.array(weights, np.float64),
                        prior_sharpness=prior_sharpness)


# ---------------------------------------------------------------------------
# Fine-fillable macro tileset construction
# ---------------------------------------------------------------------------

_MACRO_FINE_BLOCK_SEED = 0x5EED5EED
_PERIODIC_TILE_SEED = 1234
_PERIODIC_TILE_N = 8
_PERIODIC_PROFILES = (
    "cos_y", "sin2", "3d_sin", "diag2", "mixed", "bands", "3d_cos")

# Tuned macro sampling profiles / prior sharpness for the stock presets.
# Each profile is a smooth periodic target-density field used to generate a
# small periodic fine-tile WFC tiling; the aligned 2x2x2 fine blocks of that
# tiling become the macro candidates.  Unknown presets use the generic profile
# fallback order with sharpness 4.0.
_MACRO_PROFILE_BY_PRESET = {
    "caves": ("3d_sin", 12.0),
    "grove": ("cos_y", 4.0),
    "terrain": ("diag2", 12.0),
    "arches": ("mixed", 12.0),
}


def _axis_invariant(bits: int, axis: int) -> bool:
    """True if the 4x4x4 occupancy is invariant along ``axis``."""
    if axis == 0:
        l0 = bits & 0xFFFF
        return all(((bits >> (16 * k)) & 0xFFFF) == l0 for k in (1, 2, 3))
    if axis == 1:
        mask = 0
        for x in range(4):
            for z in range(4):
                mask |= 1 << (x * 16 + z)
        l0 = bits & mask
        return all(((bits >> (4 * k)) & mask) == l0 for k in (1, 2, 3))
    mask = 0
    for x in range(4):
        for y in range(4):
            mask |= 1 << (x * 16 + y * 4)
    l0 = bits & mask
    return all(((bits >> k) & mask) == l0 for k in (1, 2, 3))


def _degenerate_axes(bits: int) -> int:
    return sum(1 for axis in range(3) if _axis_invariant(bits, axis))


def _fine_block_to_macro_bits(ts: Tileset, dom: list[int]) -> int:
    """Combine 8 singleton fine-tile domains into 4x4x4 macro occupancy bits."""
    bits = 0
    for cell, (sx, sy, sz) in enumerate(SUB_COORDS):
        t = dom[cell].bit_length() - 1
        tbits = int(ts.tiles[t].bits)
        for v in range(8):
            if (tbits >> v) & 1:
                lx, ly, lz = (v >> 2) & 1, (v >> 1) & 1, v & 1
                x, y, z = 2 * sx + lx, 2 * sy + ly, 2 * sz + lz
                bits |= 1 << (x * 16 + y * 4 + z)
    return bits


def _uniform_fine_priors(ts: Tileset, sharpness: float = 4.0) -> np.ndarray:
    """Prior table with uniform base weights, used only for macro sampling."""
    fill = np.array([t.fill / 8.0 for t in ts.tiles])
    table = np.zeros((16, ts.n), dtype=np.uint64)
    for b in range(16):
        p = (b + 0.5) / 16.0
        lik = np.exp(-sharpness * np.abs(fill - p))
        table[b] = np.maximum(
            np.round(lik / lik.max() * 65535.0).astype(np.int64), 1)
    return table


def _periodic_density(profile: str, x: int, y: int, z: int, n: int) -> float:
    if profile == "sin2":
        return 0.05 + 0.90 * (np.sin(np.pi * y / n) ** 2)
    if profile == "bands":
        return 0.5 + 0.45 * np.sin(2 * np.pi * y / n)
    if profile == "cos_y":
        return 0.5 + 0.45 * np.cos(2 * np.pi * y / n)
    if profile == "diag2":
        return 0.5 + 0.45 * np.cos(2 * np.pi * (x + 2 * y + 3 * z) / n)
    if profile == "3d_sin":
        return 0.5 + 0.45 * (np.sin(2 * np.pi * x / n)
                             * np.sin(2 * np.pi * y / n)
                             * np.sin(2 * np.pi * z / n))
    if profile == "3d_cos":
        return 0.5 + 0.45 * (np.cos(2 * np.pi * x / n)
                             * np.cos(2 * np.pi * y / n)
                             * np.cos(2 * np.pi * z / n))
    if profile == "mixed":
        return (0.5 + 0.22 * np.sin(2 * np.pi * x / n)
                + 0.23 * np.cos(2 * np.pi * y / n))
    raise ValueError(f"unknown macro sampling profile {profile!r}")


def _solve_periodic_fine(ts: Tileset, n: int, seed: int,
                         priors: np.ndarray, profile: str
                         ) -> np.ndarray | None:
    """One greedy periodic fine-tile WFC solve (n^3 cells, wrap-around)."""
    nc = n ** 3
    neigh = tuple(
        tuple(((x + dx) % n) * n * n + ((y + dy) % n) * n + ((z + dz) % n)
              for dx, dy, dz in DIRS)
        for x in range(n) for y in range(n) for z in range(n))
    full = ts.full_mask()
    compat = ts.compat.tolist()
    rng = Rng(int(seed))
    dom = [full] * nc
    buckets = [min(15, max(0, int(
        _periodic_density(profile, x, y, z, n) * 16.0)))
        for x in range(n) for y in range(n) for z in range(n)]
    acache: list[dict[int, int]] = [{} for _ in range(6)]

    def allowed(direction: int, d: int) -> int:
        cache = acache[direction]
        m = cache.get(d)
        if m is not None:
            return m
        x = d
        row = compat[direction]
        m = 0
        while x:
            lsb = x & -x
            t = lsb.bit_length() - 1
            x ^= lsb
            m |= row[t]
        cache[d] = m
        return m

    def propagate(dirty: set[int]) -> bool:
        while dirty:
            cur = dirty
            dirty = set()
            for cell in cur:
                d = dom[cell]
                if not d:
                    return False
                for direction in range(6):
                    nb = neigh[cell][direction]
                    nd = dom[nb] & allowed(direction, d)
                    if nd != dom[nb]:
                        if not nd:
                            return False
                        dom[nb] = nd
                        dirty.add(nb)
        return True

    for _ in range(nc):
        best, best_pc, best_draw = -1, 65, 0
        for i in range(nc):
            pc = dom[i].bit_count()
            if pc <= 1 or pc > best_pc:
                continue
            draw = rng.next()
            if pc < best_pc or draw < best_draw:
                best, best_pc, best_draw = i, pc, draw
        if best < 0:
            return np.array([dom[i].bit_length() - 1 for i in range(nc)],
                            dtype=np.uint8)
        t = _pick(rng, dom[best], priors[buckets[best]])
        dom[best] = 1 << t
        if not propagate({best}):
            return None
    return np.array([dom[i].bit_length() - 1 for i in range(nc)],
                    dtype=np.uint8)


def _periodic_fine_tiling(ts: Tileset, profile: str, *,
                          n: int = _PERIODIC_TILE_N,
                          seed: int = _PERIODIC_TILE_SEED,
                          tries: int = 8) -> np.ndarray | None:
    priors = _uniform_fine_priors(ts)
    for s in range(int(tries)):
        tiles = _solve_periodic_fine(ts, n, int(seed) + s, priors, profile)
        if tiles is not None:
            return tiles
    return None


def _sliding_macro_pool(ts: Tileset, tiles: np.ndarray,
                        n: int = _PERIODIC_TILE_N) -> dict[int, int]:
    """All 4x4x4 blocks of 2x2x2 fine tiles in a periodic fine tiling."""
    counts: dict[int, int] = {}
    for x in range(n):
        for y in range(n):
            for z in range(n):
                bits = 0
                for sx in (0, 1):
                    for sy in (0, 1):
                        for sz in (0, 1):
                            cell = (((x + sx) % n) * n * n
                                    + ((y + sy) % n) * n + ((z + sz) % n))
                            tb = int(ts.tiles[int(tiles[cell])].bits)
                            for v in range(8):
                                if (tb >> v) & 1:
                                    lx, ly, lz = (v >> 2) & 1, (v >> 1) & 1, v & 1
                                    bits |= 1 << ((2 * sx + lx) * 16
                                                  + (2 * sy + ly) * 4
                                                  + (2 * sz + lz))
                counts[bits] = counts.get(bits, 0) + 1
    return counts


def _sample_fine_block_patterns(ts: Tileset, *,
                                per_bucket: int = 64,
                                seed: int = _MACRO_FINE_BLOCK_SEED
                                ) -> dict[int, int]:
    """Fallback: seeded independent 2x2x2 fine-tile WFC block solves."""
    rng = Rng(int(seed))
    full = ts.full_mask()
    compat = ts.compat
    priors = _uniform_fine_priors(ts)
    counts: dict[int, int] = {}
    for bucket in range(16):
        made = 0
        attempts = 0
        max_attempts = max(8, per_bucket * 4)
        while made < per_bucket and attempts < max_attempts:
            attempts += 1
            dom = [full] * 8
            ok = True
            for _step in range(8):
                choices = [i for i in range(8) if dom[i].bit_count() > 1]
                if not choices:
                    break
                cell = choices[rng.next() % len(choices)]
                t = _pick(rng, dom[cell], priors[bucket])
                dom[cell] = 1 << t
                if not _sub_propagate(dom, {cell}, compat):
                    ok = False
                    break
            if not ok:
                continue
            if any(d.bit_count() != 1 for d in dom):
                continue
            bits = _fine_block_to_macro_bits(ts, dom)
            counts[bits] = counts.get(bits, 0) + 1
            made += 1
    return counts


def _select_macro_patterns(counts: dict[int, int], limit: int
                           ) -> list[tuple[int, int, int]]:
    """Deterministically pick fill-diverse, non-planar macro patterns."""
    bins: dict[int, list[tuple[int, int, int]]] = {b: [] for b in range(16)}
    for bits, count in counts.items():
        if bits in (0, MACRO_BITS_SOLID):
            continue
        fill = bits.bit_count()
        deg = _degenerate_axes(bits)
        bins[fill // 4].append((bits, int(count), deg))
    for b in bins:
        bins[b].sort(key=lambda it: (it[2], -it[1], it[0]))
    selected: list[tuple[int, int, int]] = []
    while len(selected) < limit:
        progress = False
        for b in range(16):
            if len(selected) >= limit:
                break
            if bins[b]:
                selected.append(bins[b].pop(0))
                progress = True
        if not progress:
            break
    return selected


def _select_macro_patterns_top(counts: dict[int, int], limit: int
                               ) -> list[tuple[int, int, int]]:
    """Most frequent non-trivial patterns in the periodic tiling."""
    items = [(b, c, _degenerate_axes(b)) for b, c in counts.items()
             if b not in (0, MACRO_BITS_SOLID)]
    items.sort(key=lambda it: (-it[1], it[0]))
    return items[:max(0, int(limit))]


def _build_mts_from_counts(counts: dict[int, int], *, limit: int,
                           trivial_weight: float, prior_sharpness: float,
                           weight_adjust=None, top: bool = True
                           ) -> MacroTileset:
    if top:
        ranked = _select_macro_patterns_top(counts, min(int(limit), 62))
    else:
        ranked = _select_macro_patterns(counts, min(int(limit), 62))
    tiles: list[MacroTile] = []
    weights: list[float] = []
    for i, (bits, count, deg) in enumerate(ranked):
        tile = MacroTile(f"p{i}", bits)
        w = 1.0 if deg < 2 else 0.25
        if weight_adjust is not None:
            w = float(weight_adjust(tile, count))
        tiles.append(tile)
        weights.append(max(w, 1e-6))
    mean = sum(weights) / max(len(weights), 1) if weights else 1.0
    for name, bits in (("air", 0), ("solid", MACRO_BITS_SOLID)):
        tile = MacroTile(name, bits)
        w = max(mean * float(trivial_weight), 1e-6)
        if weight_adjust is not None:
            w = float(weight_adjust(tile, counts.get(bits, 0)))
        tiles.append(tile)
        weights.append(max(w, 1e-6))
    return MacroTileset(tiles, np.array(weights, np.float64),
                        prior_sharpness=prior_sharpness)


def _filter_fine_compatible(ts: Tileset, mts: MacroTileset,
                            prior_sharpness: float) -> MacroTileset:
    allowed = fine_compatible_macro_mask(ts, mts)
    if allowed == mts.full_mask():
        return mts
    keep = [i for i in range(mts.n) if (allowed >> i) & 1]
    if not keep:
        raise ValueError("no fine-compatible macro tiles generated")
    return MacroTileset([mts.tiles[i] for i in keep],
                        mts.base_weights[keep],
                        prior_sharpness=prior_sharpness)


def from_fine_tileset(ts: Tileset, *, limit: int = 62,
                      trivial_weight: float = 1.0,
                      prior_sharpness: float = 4.0,
                      profile: str | None = None,
                      seed: int = _PERIODIC_TILE_SEED,
                      tries: int = 8,
                      per_bucket: int = 64,
                      weight_adjust=None) -> MacroTileset:
    """Learn a fine-fillable macro tileset from a fine ``Tileset``.

    A deterministic seeded periodic fine-tile WFC solve (8x8x8 cells) is used
    to obtain a closed, tileable set of mutually face-compatible 2x2x2 fine
    blocks.  Every sliding 4x4x4 block of 2x2x2 fine cells is a fine-fillable
    macro candidate; candidates are ranked by occurrence and the top
    ``limit`` (<=62) are kept, plus low/equal-weight trivial air and solid
    tiles.  The periodic density profile spreads candidate fills across sparse
    and dense patterns and avoids the planar-slab degeneracy of raw stride-1
    sample windows.  If the periodic solve fails, a seeded independent
    2x2x2-block sampler is used as a fallback.
    """
    profiles = [profile] if profile is not None else []
    for p in _PERIODIC_PROFILES:
        if p not in profiles:
            profiles.append(p)
    counts = None
    for prof in profiles:
        tiles = _periodic_fine_tiling(ts, prof, seed=seed, tries=tries)
        if tiles is not None:
            counts = _sliding_macro_pool(ts, tiles)
            break
    if counts is None:
        counts = _sample_fine_block_patterns(ts, per_bucket=per_bucket,
                                             seed=_MACRO_FINE_BLOCK_SEED)
        mts = _build_mts_from_counts(
            counts, limit=limit, trivial_weight=trivial_weight,
            prior_sharpness=prior_sharpness, weight_adjust=weight_adjust,
            top=False)
    else:
        mts = _build_mts_from_counts(
            counts, limit=limit, trivial_weight=trivial_weight,
            prior_sharpness=prior_sharpness, weight_adjust=weight_adjust,
            top=True)
    return _filter_fine_compatible(ts, mts, prior_sharpness)


_SAMPLE_KEYS = {
    "n", "lattice", "seed", "threshold", "slope", "octaves", "radius",
    "flatten", "surface", "relief", "ridge", "width", "ground", "branch",
}


def learn_for_preset(name: str, *, limit: int = 62,
                     trivial_weight: float | None = None,
                     prior_sharpness: float | None = None,
                     source: str = "fine",
                     profile: str | None = None,
                     **sample_kw) -> tuple[Tileset, MacroTileset]:
    """Build ``(fine_ts, macro_ts)`` for a preset.

    ``source="fine"`` (default) builds the macro tileset from fine-fillable
    2x2x2 fine-tile blocks (periodic fine WFC sampling + sliding 4x4x4
    blocks); ``source="sample"`` keeps the legacy raw stride-1 sample-window
    construction.
    """
    fine_ts = get_fine_tileset(name, **sample_kw)
    if source == "fine":
        cfg = _MACRO_PROFILE_BY_PRESET.get(name)
        prof = profile if profile is not None else (cfg[0] if cfg else None)
        sharp = (prior_sharpness if prior_sharpness is not None
                 else (cfg[1] if cfg else 4.0))
        tw = 1.0 if trivial_weight is None else float(trivial_weight)
        macro_ts = from_fine_tileset(fine_ts, limit=limit,
                                     trivial_weight=tw,
                                     prior_sharpness=sharp,
                                     profile=prof)
        return fine_ts, macro_ts
    if source != "sample":
        raise ValueError("source must be 'fine' or 'sample'")
    options = dict(PRESET_OPTIONS.get(name, {}))
    builder_kw = {k: options[k] for k in options if k in _SAMPLE_KEYS}
    builder_kw.update(sample_kw)
    sample = make_sample(name, **builder_kw)
    tw = 0.02 if trivial_weight is None else float(trivial_weight)
    sharp = 4.0 if prior_sharpness is None else float(prior_sharpness)
    macro_ts = from_sample(sample, limit=limit,
                           trivial_weight=tw,
                           prior_sharpness=sharp)
    return fine_ts, macro_ts


def get_hier(name: str, **kw) -> tuple[Tileset, MacroTileset]:
    """Convenience alias for :func:`learn_for_preset`."""
    return learn_for_preset(name, **kw)


# ---------------------------------------------------------------------------
# Macro density
# ---------------------------------------------------------------------------

def macro_density(kind: str, cx: int, cy: int, cz: int,
                  field_args: dict | None = None, *,
                  seed: int = 0, biomes: bool = False) -> np.ndarray:
    """64 target fill fractions for macro cells of chunk ``(cx,cy,cz)``.

    Evaluates the existing density field at the centre voxel of each macro
    cell: local voxel ``(mx*4+2, my*4+2, mz*4+2)``.  Output is indexed by the
    macro cell raster index ``(mx<<4)|(my<<2)|mz``.
    """
    args = dict(field_args or {})
    vol = dn.field(kind, int(cx), int(cy), int(cz), 1, 1, 1,
                   seed=seed, biomes=biomes, **args)
    out = np.zeros(MNC, dtype=np.float64)
    for cell, (mx, my, mz) in enumerate(MACRO_COORDS):
        out[cell] = vol[mx * 4 + 2, my * 4 + 2, mz * 4 + 2]
    return out


def macro_density_words(density: np.ndarray) -> np.ndarray:
    """(64,) macro densities in [0,1] -> 4 words of 16 4-bit buckets."""
    buckets = np.clip(np.asarray(density, np.float64) * 16.0, 0, 15).astype(np.int64)
    if buckets.shape != (MNC,):
        raise ValueError("macro density must have 64 entries")
    words = np.zeros(MNC // 16, dtype=np.uint64)
    for i in range(MNC):
        words[i >> 4] |= np.uint64(int(buckets[i]) << ((i & 15) * 4))
    return words


def macro_buckets_from_words(words: np.ndarray) -> np.ndarray:
    words = np.asarray(words)
    if words.shape != (MNC // 16,):
        raise ValueError("macro density words must have 4 entries")
    return np.array([(int(words[i >> 4]) >> ((i & 15) * 4)) & 0xF
                     for i in range(MNC)], dtype=np.int64)


# ---------------------------------------------------------------------------
# Macro-level WFC solver
# ---------------------------------------------------------------------------

def _macro_seam_mask(mts: MacroTileset, ndom: int, direction: int,
                     tol: int, cache: dict) -> int:
    """Mask of macro tiles compatible (<= tol socket bits) with ``ndom``."""
    if tol >= MACRO_MAX_TOL:
        return mts.full_mask()
    m = 0
    d = int(ndom)
    if tol == 0:
        while d:
            t = (d & -d).bit_length() - 1
            d &= d - 1
            m |= int(mts.compat[direction ^ 1, t])
        return m
    row = mts.macro_face[direction]
    while d:
        t = (d & -d).bit_length() - 1
        d &= d - 1
        s = int(mts.macro_face[direction ^ 1, t])
        key = (direction, tol, s)
        sub = cache.get(key)
        if sub is None:
            sub = 0
            for u in range(mts.n):
                if int(row[u] ^ s).bit_count() <= tol:
                    sub |= 1 << u
            cache[key] = sub
        m |= sub
    return m


def _macro_propagate(dom: list[int], dirty: set[int],
                     compat: np.ndarray) -> bool:
    while dirty:
        current, dirty = dirty, set()
        for cell in current:
            d = dom[cell]
            if not d:
                return False
            for direction in range(6):
                n = MACRO_NEIGHBOUR[cell][direction]
                if n < 0:
                    continue
                nd = dom[n] & allowed_mask(compat[direction], d)
                if nd != dom[n]:
                    if not nd:
                        return False
                    dom[n] = nd
                    dirty.add(n)
    return True


SUB_COORDS = [(sx, sy, sz) for sx in (0, 1) for sy in (0, 1)
              for sz in (0, 1)]
SUB_NEIGHBOUR = [
    [(sx + dx) * 4 + (sy + dy) * 2 + (sz + dz)
     if 0 <= sx + dx < 2 and 0 <= sy + dy < 2 and 0 <= sz + dz < 2 else -1
     for dx, dy, dz in DIRS]
    for (sx, sy, sz) in SUB_COORDS]


def _sub_propagate(dom: list[int], dirty: set[int],
                   compat: np.ndarray) -> bool:
    while dirty:
        current, dirty = dirty, set()
        for cell in current:
            d = dom[cell]
            if not d:
                return False
            for direction in range(6):
                n = SUB_NEIGHBOUR[cell][direction]
                if n < 0:
                    continue
                nd = dom[n] & allowed_mask(compat[direction], d)
                if nd != dom[n]:
                    if not nd:
                        return False
                    dom[n] = nd
                    dirty.add(n)
    return True


def _sub_feasible(dom: list[int], compat: np.ndarray) -> bool:
    """Existence check for the 8 fine sub-cells of one macro cell."""
    best, best_pc = -1, 65
    for i, d in enumerate(dom):
        pc = d.bit_count()
        if 1 < pc < best_pc:
            best, best_pc = i, pc
    if best < 0:
        return all(d.bit_count() == 1 for d in dom)
    bits = dom[best]
    while bits:
        t = (bits & -bits).bit_length() - 1
        bits &= bits - 1
        trial = list(dom)
        trial[best] = 1 << t
        if _sub_propagate(trial, {best}, compat) and _sub_feasible(trial, compat):
            return True
    return False


def fine_compatible_macro_mask(ts: Tileset, mts: MacroTileset) -> int:
    """Mask of macro tiles whose 8 sub-blocks admit a fine WFC filling.

    For each macro tile, the eight 2x2x2 fine sub-cells get the domains forced
    by the tile's three outer macro-boundary sockets per sub-cell, then a
    small exact fine-adjacency feasibility check (propagation + backtracking
    over the 8 sub-cells) decides whether the tile is usable.  Restricting the
    macro domain to this mask guarantees the fine solver has a fill whenever
    macro constraints are exact (and avoids macro tiles whose outer sockets
    cannot be continued by the fine tileset).
    """
    socket_eq = rf.socket_table(ts, 0)
    full_fine = ts.full_mask()
    compat = ts.compat
    mask = 0
    for ti in range(mts.n):
        dom = []
        good = True
        for (sx, sy, sz) in SUB_COORDS:
            d = full_fine
            for axis in range(3):
                if axis == 0:
                    direction = NX if sx == 0 else PX
                elif axis == 1:
                    direction = NY if sy == 0 else PY
                else:
                    direction = NZ if sz == 0 else PZ
                s = mts.boundary_socket(ti, sx, sy, sz, direction)
                d &= int(socket_eq[direction, s])
                if not d:
                    break
            if not d:
                good = False
                break
            dom.append(d)
        if not good:
            continue
        dirty = {i for i in range(8) if dom[i] != full_fine}
        if not _sub_propagate(dom, dirty, compat):
            continue
        if _sub_feasible(dom, compat):
            mask |= 1 << ti
    return mask


def generate_chunk_macro(mts: MacroTileset, cx: int, cy: int, cz: int,
                         seed: int, *, world: dict | None = None,
                         density: np.ndarray | None = None,
                         tolerance: int = 0,
                         allowed_mask: int | None = None
                         ) -> tuple[np.ndarray, int]:
    """One macro-level attempt.  Returns ``(macro_tiles, tolerance)``.

    ``world`` is keyed by Morton macro-cell keys; stored values are domain
    masks.  All-255 macro ids signal failure.  ``tolerance=-1`` picks the
    smallest satisfiable tolerance per boundary cell (0..16).  ``allowed_mask``
    optionally restricts the macro tile domain (used for fine compatibility).
    """
    world = {} if world is None else world
    if density is None:
        buckets = macro_buckets_from_words(macro_density_words(np.full(MNC, 0.5)))
    else:
        buckets = macro_buckets_from_words(macro_density_words(density))
    full = mts.full_mask() if allowed_mask is None else (int(allowed_mask) & mts.full_mask())
    if not full:
        return FAILED_MACRO.copy(), 0
    compat = mts.compat
    rng = Rng(int(seed))
    used = 0
    cache: dict = {}
    dom = [full] * MNC
    gx0, gy0, gz0 = int(cx) * MACRO_CH, int(cy) * MACRO_CH, int(cz) * MACRO_CH

    # 1) seam constraints from stored neighbouring macro chunks
    for cell in range(MNC):
        x, y, z = MACRO_COORDS[cell]
        if 1 <= x <= MACRO_CH - 2 and 1 <= y <= MACRO_CH - 2 \
                and 1 <= z <= MACRO_CH - 2:
            continue
        hits = []
        wx, wy, wz = gx0 + x, gy0 + y, gz0 + z
        for direction, (dx, dy, dz) in enumerate(DIRS):
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < MACRO_CH and 0 <= ny < MACRO_CH and 0 <= nz < MACRO_CH:
                continue
            key = macro_cell_key(wx + dx, wy + dy, wz + dz)
            ndom = world.get(key)
            if ndom is not None:
                hits.append((direction, int(ndom)))
        if not hits:
            continue
        if tolerance >= 0:
            d = full
            for direction, ndom in hits:
                d &= _macro_seam_mask(mts, ndom, direction, tolerance, cache)
                if not d:
                    return FAILED_MACRO.copy(), tolerance
            dom[cell] = d
            used = max(used, tolerance)
            continue
        d = 0
        for tol in range(MACRO_MAX_TOL + 1):
            d = full
            for direction, ndom in hits:
                d &= _macro_seam_mask(mts, ndom, direction, tol, cache)
                if not d:
                    break
            if d:
                used = max(used, tol)
                break
        if not d:
            return FAILED_MACRO.copy(), MACRO_MAX_TOL
        dom[cell] = d

    dirty = {i for i in range(MNC) if dom[i] != full}
    if not _macro_propagate(dom, dirty, compat):
        return FAILED_MACRO.copy(), used

    # 2) MRV collapse with the same RNG/tie-break as reference.py
    for _ in range(MNC):
        best, best_pc, best_draw = -1, 65, 0
        for i in range(MNC):
            pc = dom[i].bit_count()
            if pc <= 1 or pc > best_pc:
                continue
            draw = rng.next()
            if pc < best_pc or draw < best_draw:
                best, best_pc, best_draw = i, pc, draw
        if best < 0:
            return np.array([dom[i].bit_length() - 1 for i in range(MNC)],
                            dtype=np.uint8), used
        t = _pick(rng, dom[best], mts.priors[buckets[best]])
        dom[best] = 1 << t
        if not _macro_propagate(dom, {best}, compat):
            return FAILED_MACRO.copy(), used
    return np.array([dom[i].bit_length() - 1 for i in range(MNC)],
                    dtype=np.uint8), used


def run_macro(mts: MacroTileset, cx: int, cy: int, cz: int, seed: int, *,
              world: dict | None = None, density: np.ndarray | None = None,
              allowed_mask: int | None = None,
              max_attempts: int = 3) -> tuple[np.ndarray, int, int]:
    """Macro retry ladder.  Returns ``(tiles, tolerance, attempts)``."""
    attempt = 0
    last = 0
    for level in MACRO_LADDER:
        for a in range(max_attempts):
            tiles, used = generate_chunk_macro(
                mts, cx, cy, cz, int(seed) + a * ATTEMPT_STRIDE,
                world=world, density=density, tolerance=level,
                allowed_mask=allowed_mask)
            attempt += 1
            last = used
            if not (tiles == UNSET).any():
                return tiles, used, attempt
    return FAILED_MACRO.copy(), last, attempt


# ---------------------------------------------------------------------------
# Fine-level WFC solver (macro-constrained)
# ---------------------------------------------------------------------------

def fine_tiles_to_voxels(ts: Tileset, tiles: np.ndarray) -> np.ndarray:
    """(512,) fine tile ids -> (16,16,16) material array like World._raw_voxels."""
    tiles = np.asarray(tiles, dtype=np.int64)
    if tiles.shape != (FNC,):
        raise ValueError("fine tiles must have 512 entries")
    mats = ts.tile_materials()[tiles]                  # (512, 8)
    return (mats.reshape(FINE_CH, FINE_CH, FINE_CH, 2, 2, 2)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(CHUNK_VOX, CHUNK_VOX, CHUNK_VOX))


def generate_chunk_fine(ts: Tileset, mts: MacroTileset,
                        macro_tiles: np.ndarray, cx: int, cy: int, cz: int,
                        seed: int, *, world: dict | None = None,
                        tolerance: int = 0,
                        bucket_override: np.ndarray | None = None
                        ) -> tuple[np.ndarray, int]:
    """One macro-constrained fine attempt.  Returns ``(fine_tiles, tolerance)``.

    ``macro_tiles`` is the 64-entry macro solution of this chunk.  ``world`` is
    keyed by Morton fine-cell keys.  ``bucket_override`` is an optional
    (512,) array of explicit prior buckets 0..15 for tests.
    """
    world = {} if world is None else world
    macro_tiles = np.asarray(macro_tiles)
    if macro_tiles.shape != (MNC,):
        raise ValueError("macro_tiles must have 64 entries")
    full = ts.full_mask()
    compat = ts.compat
    rng = Rng(int(seed))
    used = 0

    # density buckets from macro sub-blocks (or explicit override)
    if bucket_override is not None:
        buckets = np.asarray(bucket_override, dtype=np.int64)
        if buckets.shape != (FNC,):
            raise ValueError("bucket_override must have 512 entries")
        if ((buckets < 0) | (buckets > 15)).any():
            raise ValueError("bucket_override values must be in 0..15")
    else:
        buckets = np.zeros(FNC, dtype=np.int64)
        for cell, (x, y, z) in enumerate(rf.COORDS):
            midx = ((x >> 1) << 4) | ((y >> 1) << 2) | (z >> 1)
            mt = int(macro_tiles[midx])
            if not (0 <= mt < mts.n):
                raise ValueError(f"macro tile id {mt} out of range")
            sub = ((x & 1) << 2) | ((y & 1) << 1) | (z & 1)
            buckets[cell] = mts.sub_buckets[mt][sub]

    tables = {t: rf.socket_table(ts, t)
              for t in range(rf.MAX_TOL + 1)
              if t >= tolerance or tolerance < 0}
    socket_eq = rf.socket_table(ts, 0)

    # 1a) macro boundary sockets constrain every fine cell on its three
    #     macro-boundary faces (one per axis)
    dom = [full] * FNC
    for cell, (x, y, z) in enumerate(rf.COORDS):
        midx = ((x >> 1) << 4) | ((y >> 1) << 2) | (z >> 1)
        mt = int(macro_tiles[midx])
        if not (0 <= mt < mts.n):
            raise ValueError(f"macro tile id {mt} out of range")
        sx, sy, sz = x & 1, y & 1, z & 1
        d = full
        for axis in range(3):
            if axis == 0:
                direction = NX if sx == 0 else PX
            elif axis == 1:
                direction = NY if sy == 0 else PY
            else:
                direction = NZ if sz == 0 else PZ
            s = mts.boundary_socket(mt, sx, sy, sz, direction)
            d &= int(socket_eq[direction, s])
            if not d:
                return FAILED_FINE.copy(), (tolerance if tolerance >= 0 else 0)
        dom[cell] = d

    # 1b) seam constraints from stored neighbouring fine chunks
    gx0, gy0, gz0 = int(cx) * FINE_CH, int(cy) * FINE_CH, int(cz) * FINE_CH
    for cell in range(FNC):
        x, y, z = rf.COORDS[cell]
        if 1 <= x <= FINE_CH - 2 and 1 <= y <= FINE_CH - 2 \
                and 1 <= z <= FINE_CH - 2:
            continue
        hits = []
        wx, wy, wz = gx0 + x, gy0 + y, gz0 + z
        for direction, (dx, dy, dz) in enumerate(DIRS):
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < FINE_CH and 0 <= ny < FINE_CH and 0 <= nz < FINE_CH:
                continue
            key = fine_cell_key(wx + dx, wy + dy, wz + dz)
            ndom = world.get(key)
            if ndom is not None:
                hits.append((direction, int(ndom)))
        if not hits:
            continue
        if tolerance >= 0:
            d = dom[cell]
            for direction, ndom in hits:
                d &= rf._seam_mask(ts, tables[tolerance], ndom, direction)
                if not d:
                    return FAILED_FINE.copy(), tolerance
            dom[cell] = d
            used = max(used, tolerance)
            continue
        base = dom[cell]
        d = 0
        for tol in range(rf.MAX_TOL + 1):
            d = base
            for direction, ndom in hits:
                d &= rf._seam_mask(ts, tables[tol], ndom, direction)
                if not d:
                    break
            if d:
                used = max(used, tol)
                break
        if not d:
            return FAILED_FINE.copy(), rf.MAX_TOL
        dom[cell] = d

    dirty = {i for i in range(FNC) if dom[i] != full}
    if not rf._propagate(dom, dirty, compat):
        return FAILED_FINE.copy(), used

    # 2) MRV collapse (identical to reference.generate_chunk)
    for _ in range(FNC):
        best, best_pc, best_draw = -1, 65, 0
        for i in range(FNC):
            pc = dom[i].bit_count()
            if pc <= 1 or pc > best_pc:
                continue
            draw = rng.next()
            if pc < best_pc or draw < best_draw:
                best, best_pc, best_draw = i, pc, draw
        if best < 0:
            return np.array([dom[i].bit_length() - 1 for i in range(FNC)],
                            dtype=np.uint8), used
        t = _pick(rng, dom[best], ts.priors[buckets[best]])
        dom[best] = 1 << t
        if not rf._propagate(dom, {best}, compat):
            return FAILED_FINE.copy(), used
    return np.array([dom[i].bit_length() - 1 for i in range(FNC)],
                    dtype=np.uint8), used


def run_fine(ts: Tileset, mts: MacroTileset, macro_tiles: np.ndarray,
             cx: int, cy: int, cz: int, seed: int, *,
             world: dict | None = None,
             bucket_override: np.ndarray | None = None,
             max_attempts: int = 3) -> tuple[np.ndarray, int, int]:
    """Fine retry ladder.  Returns ``(tiles, tolerance, attempts)``."""
    attempt = 0
    last = 0
    for level in FINE_LADDER:
        for a in range(max_attempts):
            tiles, used = generate_chunk_fine(
                ts, mts, macro_tiles, cx, cy, cz,
                int(seed) + a * ATTEMPT_STRIDE, world=world,
                tolerance=level, bucket_override=bucket_override)
            attempt += 1
            last = used
            if not (tiles == UNSET).any():
                return tiles, used, attempt
    return FAILED_FINE.copy(), last, attempt


# ---------------------------------------------------------------------------
# Morton world storage helpers
# ---------------------------------------------------------------------------

def store_fine_chunk(world: dict, cx: int, cy: int, cz: int,
                     tiles: np.ndarray) -> None:
    """Store a solved fine chunk's singleton domains at its Morton keys."""
    tiles = np.asarray(tiles)
    if tiles.shape != (FNC,):
        raise ValueError("fine tiles must have 512 entries")
    for cell, (x, y, z) in enumerate(rf.COORDS):
        t = int(tiles[cell])
        if t == UNSET:
            raise ValueError("cannot store failed fine tiles")
        world[fine_cell_key_local(cx, cy, cz, x, y, z)] = 1 << t


def store_macro_chunk(world: dict, cx: int, cy: int, cz: int,
                      tiles: np.ndarray) -> None:
    """Store a solved macro chunk's singleton domains at its Morton keys."""
    tiles = np.asarray(tiles)
    if tiles.shape != (MNC,):
        raise ValueError("macro tiles must have 64 entries")
    for cell, (x, y, z) in enumerate(MACRO_COORDS):
        t = int(tiles[cell])
        if t == UNSET:
            raise ValueError("cannot store failed macro tiles")
        world[macro_cell_key_local(cx, cy, cz, x, y, z)] = 1 << t


def chunks_in_fine_world(world: dict) -> set[tuple[int, int, int]]:
    """Chunk coordinates represented by Morton fine keys in ``world``."""
    out = set()
    for key in world:
        wx, wy, wz = decode_fine_cell_key(key)
        out.add((wx // FINE_CH, wy // FINE_CH, wz // FINE_CH))
    return out


# ---------------------------------------------------------------------------
# Hierarchical chunk / region generation
# ---------------------------------------------------------------------------

@dataclass
class HierChunkResult:
    coords: tuple[int, int, int]
    ok: bool
    fine_tiles: np.ndarray
    macro_tiles: np.ndarray
    voxels: np.ndarray
    tolerance: int = 0
    macro_tolerance: int = 0
    fine_tolerance: int = 0
    attempts: int = 0
    macro_attempts: int = 0
    fine_attempts: int = 0
    stats: dict = field(default_factory=dict)

    def __getitem__(self, key: str):
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None


def _attempt_seed(seed: int, outer: int) -> int:
    return (int(seed) + int(outer) * ATTEMPT_STRIDE) & M64


def generate_chunk(ts: Tileset, mts: MacroTileset,
                   cx: int, cy: int, cz: int, seed: int, *,
                   fine_world: dict | None = None,
                   macro_world: dict | None = None,
                   macro_density: np.ndarray | None = None,
                   max_attempts: int = 4,
                   bucket_override: np.ndarray | None = None,
                   macro_allowed_mask: int | None = None
                   ) -> HierChunkResult:
    """Solve one chunk hierarchically: macro first, then macro-constrained fine.

    Worlds are Morton-keyed dicts; they are updated only on success.  See the
    module docstring for the exact deterministic seed/retry derivation.
    """
    cx, cy, cz = int(cx), int(cy), int(cz)
    if fine_world is None:
        fine_world = {}
    if macro_world is None:
        macro_world = {}
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if macro_density is None:
        md = np.full(MNC, 0.5, dtype=np.float64)
    else:
        md = np.asarray(macro_density, dtype=np.float64)
        if md.shape != (MNC,):
            raise ValueError("macro_density must have 64 entries")
    if macro_allowed_mask is None:
        macro_allowed_mask = fine_compatible_macro_mask(ts, mts)

    total_macro_att = 0
    total_fine_att = 0
    last_macro_tol = 0
    last_fine_tol = 0
    last_macro = FAILED_MACRO.copy()
    last_fine = FAILED_FINE.copy()

    for outer in range(max_attempts):
        base = _attempt_seed(seed, outer)
        macro_seed = base ^ MACRO_SEED_SALT
        fine_seed = base ^ FINE_SEED_SALT
        mt, mtol, matt = run_macro(
            mts, cx, cy, cz, macro_seed, world=macro_world, density=md,
            allowed_mask=macro_allowed_mask, max_attempts=1)
        total_macro_att += matt
        last_macro_tol = mtol
        last_macro = mt
        if (mt == UNSET).any():
            continue
        ft, ftol, fatt = run_fine(
            ts, mts, mt, cx, cy, cz, fine_seed, world=fine_world,
            bucket_override=bucket_override, max_attempts=1)
        total_fine_att += fatt
        last_fine_tol = ftol
        last_fine = ft
        if (ft == UNSET).any():
            continue

        store_macro_chunk(macro_world, cx, cy, cz, mt)
        store_fine_chunk(fine_world, cx, cy, cz, ft)
        vox = fine_tiles_to_voxels(ts, ft)
        tol = max(mtol, ftol)
        stats = {
            "ok": True,
            "outer_attempts": outer + 1,
            "macro_attempts": total_macro_att,
            "fine_attempts": total_fine_att,
            "attempts": total_macro_att + total_fine_att,
            "macro_tolerance": mtol,
            "fine_tolerance": ftol,
            "macro_fill": float(np.mean(
                [mts.tiles[int(t)].fill / 64.0 for t in mt])),
            "fine_fill": float((vox != 0).mean()),
        }
        return HierChunkResult(
            coords=(cx, cy, cz), ok=True, fine_tiles=ft, macro_tiles=mt,
            voxels=vox, tolerance=tol, macro_tolerance=mtol,
            fine_tolerance=ftol, attempts=total_macro_att + total_fine_att,
            macro_attempts=total_macro_att, fine_attempts=total_fine_att,
            stats=stats)

    tol = max(last_macro_tol, last_fine_tol)
    stats = {
        "ok": False,
        "outer_attempts": max_attempts,
        "macro_attempts": total_macro_att,
        "fine_attempts": total_fine_att,
        "attempts": total_macro_att + total_fine_att,
        "macro_tolerance": last_macro_tol,
        "fine_tolerance": last_fine_tol,
    }
    return HierChunkResult(
        coords=(cx, cy, cz), ok=False, fine_tiles=FAILED_FINE.copy(),
        macro_tiles=FAILED_MACRO.copy(),
        voxels=np.zeros((CHUNK_VOX, CHUNK_VOX, CHUNK_VOX), dtype=np.uint8),
        tolerance=tol, macro_tolerance=last_macro_tol,
        fine_tolerance=last_fine_tol,
        attempts=total_macro_att + total_fine_att,
        macro_attempts=total_macro_att, fine_attempts=total_fine_att,
        stats=stats)


def stitch_volume(results: dict) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Stack chunk voxels of ``results`` into one array and world origin."""
    if not results:
        raise ValueError("empty region")
    norm = {tuple(int(v) for v in c): r for c, r in results.items()}
    coords = list(norm)
    lo = [min(c[i] for c in coords) for i in range(3)]
    hi = [max(c[i] for c in coords) for i in range(3)]
    size = [(hi[i] - lo[i] + 1) * CHUNK_VOX for i in range(3)]
    vol = np.zeros(size, dtype=np.uint8)
    for c in coords:
        res = norm[c]
        vox = res.voxels if hasattr(res, "voxels") else res["voxels"]
        off = [(c[i] - lo[i]) * CHUNK_VOX for i in range(3)]
        vol[off[0]:off[0] + CHUNK_VOX,
            off[1]:off[1] + CHUNK_VOX,
            off[2]:off[2] + CHUNK_VOX] = vox
    origin = tuple(v * CHUNK_VOX for v in lo)
    return vol, origin


def generate_region(ts: Tileset, mts: MacroTileset, coords, seed: int, *,
                    field: str = "uniform", field_args: dict | None = None,
                    biomes: bool = False,
                    max_attempts: int = 4,
                    fine_world: dict | None = None,
                    macro_world: dict | None = None,
                    bucket_override: np.ndarray | None = None,
                    return_volume: bool = False):
    """Generate chunks neighbour-first with shared Morton-keyed worlds.

    Returns ``{coords: HierChunkResult}``, or ``(results, volume, origin)``
    when ``return_volume=True``.
    """
    from .world import chunk_seed

    if fine_world is None:
        fine_world = {}
    if macro_world is None:
        macro_world = {}
    pending = {tuple(int(v) for v in c) for c in coords}
    results: dict[tuple[int, int, int], HierChunkResult] = {}
    present = chunks_in_fine_world(fine_world)
    allowed_macro = fine_compatible_macro_mask(ts, mts)
    while pending:
        def key(c):
            cx, cy, cz = c
            n = sum(1 for dx, dy, dz in DIRS
                    if (cx + dx, cy + dy, cz + dz) in present)
            return (-n, c)
        best = min(pending, key=key)
        md = macro_density(field, *best, field_args=field_args,
                           seed=seed, biomes=biomes)
        res = generate_chunk(
            ts, mts, *best, chunk_seed(seed, *best),
            fine_world=fine_world, macro_world=macro_world,
            macro_density=md, max_attempts=max_attempts,
            bucket_override=bucket_override,
            macro_allowed_mask=allowed_macro)
        if not res.ok:
            raise RuntimeError(f"hierarchical WFC found no fill for chunk {best}")
        results[best] = res
        present.add(best)
        pending.discard(best)
    if return_volume:
        vol, origin = stitch_volume(results)
        return results, vol, origin
    return results


# ---------------------------------------------------------------------------
# Validation / seam reporting
# ---------------------------------------------------------------------------

def check_macro_chunk(mts: MacroTileset,
                      macro_tiles: np.ndarray) -> list[tuple[int, int, int]]:
    """Strict face-adjacency violations inside one macro chunk."""
    tiles = np.asarray(macro_tiles)
    bad = []
    for cell in range(MNC):
        t = int(tiles[cell])
        if t == UNSET:
            continue
        for direction in range(6):
            n = MACRO_NEIGHBOUR[cell][direction]
            if n < 0:
                continue
            u = int(tiles[n])
            if u == UNSET:
                continue
            if not ((int(mts.compat[direction, t]) >> u) & 1):
                bad.append((cell, direction, n))
    return bad


def check_macro_seam(mts: MacroTileset, a: np.ndarray, b: np.ndarray,
                     axis: int) -> int:
    """Number of differing 16-bit macro socket bits on shared face a(low)/b."""
    a = np.asarray(a)
    b = np.asarray(b)
    direction = axis * 2
    bad = 0
    for cell in range(MNC):
        xyz = MACRO_COORDS[cell]
        if xyz[axis] != MACRO_CH - 1:
            continue
        # Compare with the matching cell on b's low face (not b[-1]).
        nb = list(xyz)
        nb[axis] = 0
        n = macro_idx_of(*nb)
        t, u = int(a[cell]), int(b[n])
        bad += int(int(mts.macro_face[direction, t])
                   ^ int(mts.macro_face[direction ^ 1, u])).bit_count()
    return bad


def _result_get(res, name: str):
    if hasattr(res, name):
        return getattr(res, name)
    return res[name]


def _norm_results(results: dict):
    return {tuple(int(v) for v in c): r for c, r in results.items()}


def fine_seam_report(ts: Tileset, results: dict) -> dict:
    """Per chunk/axis mismatching fine face voxels with +axis neighbours."""
    norm = _norm_results(results)
    out = {}
    for c in norm:
        axes = {}
        for axis in range(3):
            other = list(c)
            other[axis] += 1
            other = tuple(other)
            if other in norm:
                axes[axis] = rf.check_seam(
                    ts, _result_get(norm[c], "fine_tiles"),
                    _result_get(norm[other], "fine_tiles"), axis)
        out[c] = axes
    return out


def macro_seam_report(mts: MacroTileset, results: dict) -> dict:
    """Per chunk/axis differing macro socket bits with +axis neighbours."""
    norm = _norm_results(results)
    out = {}
    for c in norm:
        axes = {}
        for axis in range(3):
            other = list(c)
            other[axis] += 1
            other = tuple(other)
            if other in norm:
                axes[axis] = check_macro_seam(
                    mts, _result_get(norm[c], "macro_tiles"),
                    _result_get(norm[other], "macro_tiles"), axis)
        out[c] = axes
    return out


def seam_report(ts: Tileset, mts: MacroTileset, results: dict) -> dict:
    """Combined fine+macro seam report: ``{coords: {axis: {fine, macro}}}``."""
    norm = _norm_results(results)
    out = {}
    for c in norm:
        axes = {}
        for axis in range(3):
            other = list(c)
            other[axis] += 1
            other = tuple(other)
            if other in norm:
                axes[axis] = {
                    "fine": rf.check_seam(
                        ts, _result_get(norm[c], "fine_tiles"),
                        _result_get(norm[other], "fine_tiles"), axis),
                    "macro": check_macro_seam(
                        mts, _result_get(norm[c], "macro_tiles"),
                        _result_get(norm[other], "macro_tiles"), axis),
                }
        out[c] = axes
    return out


def validate_world(ts: Tileset, mts: MacroTileset,
                   fine_world: dict, macro_world: dict) -> dict:
    """Count stored cells and exact adjacency violations over Morton worlds.

    All stored domains are expected to be singletons.  Violations include
    across-chunk seams (which may be relaxed by the tolerance ladder).
    """
    fine_cells = fine_bad = macro_cells = macro_bad = 0
    for key, dom in fine_world.items():
        dom = int(dom)
        if dom <= 0 or (dom & (dom - 1)):
            continue
        t = dom.bit_length() - 1
        wx, wy, wz = decode_fine_cell_key(key)
        fine_cells += 1
        for direction, (dx, dy, dz) in enumerate(DIRS):
            nk = fine_cell_key(wx + dx, wy + dy, wz + dz)
            ndom = fine_world.get(nk)
            if ndom is None:
                continue
            ndom = int(ndom)
            if ndom <= 0 or (ndom & (ndom - 1)):
                continue
            u = ndom.bit_length() - 1
            if not ((int(ts.compat[direction, t]) >> u) & 1):
                fine_bad += 1
    for key, dom in macro_world.items():
        dom = int(dom)
        if dom <= 0 or (dom & (dom - 1)):
            continue
        t = dom.bit_length() - 1
        mx, my, mz = decode_macro_cell_key(key)
        macro_cells += 1
        for direction, (dx, dy, dz) in enumerate(DIRS):
            nk = macro_cell_key(mx + dx, my + dy, mz + dz)
            ndom = macro_world.get(nk)
            if ndom is None:
                continue
            ndom = int(ndom)
            if ndom <= 0 or (ndom & (ndom - 1)):
                continue
            u = ndom.bit_length() - 1
            if not ((int(mts.compat[direction, t]) >> u) & 1):
                macro_bad += 1
    return {
        "fine_cells": fine_cells,
        "fine_violations": fine_bad,
        "macro_cells": macro_cells,
        "macro_violations": macro_bad,
    }
