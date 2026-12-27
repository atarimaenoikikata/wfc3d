"""Deterministic 3D biome regions for the WFC density fields.

A biome is a regional variation of a density field: the same field family with
different parameters (cave band height, island altitude, relief, solidity, ...).
Biome membership is a smooth function of **world voxel coordinates** and the
world seed, so it is:

* infinite and chunk-order independent (every chunk evaluates the same map),
* seed-dependent (a new seed rearranges the regions),
* independent of chunk boundaries (no seams from the biome map itself).

The host blends the target fill fractions of the biome fields; the GPC still
receives only the usual 512 density buckets.  ``biomes=False`` keeps the
original single-field path bit-identical.

The special ``mixed`` field uses the same biome map to switch between terrain
*families* (caverns, islands, terrain, spires, plateaus), and always enables
biomes.

The :class:`Biome` record deliberately carries only density parameters today.
Future per-biome palette/material data can be attached to it without changing
how the WFC solver works.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np

CELLS = 16               # voxels per chunk side (kept in sync with density.py)
BIOME_SCALE = 96.0       # noise wavelength in voxels (~6 chunks)
BIOME_WARP = 22.0        # domain-warp amplitude in voxels
BIOME_TEMPERATURE = 0.06 # softmax sharpness of the biome weights
BIOME_MIXED_TEMPERATURE = 0.04  # sharper field-family borders for "mixed"

M64 = (1 << 64) - 1


@dataclass(frozen=True)
class Biome:
    """One regional variation of a density field."""

    name: str
    kind: str
    args: dict = dc_field(default_factory=dict)
    weight: float = 1.0


# ---------------------------------------------------------------------------
# Hash / value noise (arbitrary integer coordinates, no periodicity)
# ---------------------------------------------------------------------------

def _mix(h):
    h ^= h >> np.uint64(33)
    h = (h * np.uint64(0xFF51AFD7ED558CCD)) & np.uint64(M64)
    h ^= h >> np.uint64(33)
    h = (h * np.uint64(0xC4CEB9FE1A85EC53)) & np.uint64(M64)
    h ^= h >> np.uint64(33)
    return h


def _hash(ix, iy, iz, seed):
    h = (np.asarray(ix, np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
         + np.asarray(iy, np.int64).astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
         + np.asarray(iz, np.int64).astype(np.uint64) * np.uint64(0x165667B19E3779F9)
         + np.uint64((int(seed) & M64) * 0x27D4EB2F165667C5 & M64))
    return (_mix(h) >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))


def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _noise3(x, y, z, scale: float, seed: int) -> np.ndarray:
    """Smooth value noise in [0, 1) at world voxel coordinates."""
    u, v, w = x / scale, y / scale, z / scale
    i0 = np.floor(u).astype(np.int64)
    j0 = np.floor(v).astype(np.int64)
    k0 = np.floor(w).astype(np.int64)
    fx, fy, fz = _fade(u - i0), _fade(v - j0), _fade(w - k0)
    c000 = _hash(i0, j0, k0, seed)
    c100 = _hash(i0 + 1, j0, k0, seed)
    c010 = _hash(i0, j0 + 1, k0, seed)
    c110 = _hash(i0 + 1, j0 + 1, k0, seed)
    c001 = _hash(i0, j0, k0 + 1, seed)
    c101 = _hash(i0 + 1, j0, k0 + 1, seed)
    c011 = _hash(i0, j0 + 1, k0 + 1, seed)
    c111 = _hash(i0 + 1, j0 + 1, k0 + 1, seed)
    lerp = lambda p, q, t: p + (q - p) * t
    x00 = lerp(c000, c100, fx)
    x10 = lerp(c010, c110, fx)
    x01 = lerp(c001, c101, fx)
    x11 = lerp(c011, c111, fx)
    return lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz)


def _voxel_coords(cx, cy, cz, nx, ny, nz):
    x = (np.arange(nx * CELLS, dtype=np.float64) + cx * CELLS)[:, None, None]
    y = (np.arange(ny * CELLS, dtype=np.float64) + cy * CELLS)[None, :, None]
    z = (np.arange(nz * CELLS, dtype=np.float64) + cz * CELLS)[None, None, :]
    return x, y, z


# ---------------------------------------------------------------------------
# Built-in biome sets: regional variants of each density field
# ---------------------------------------------------------------------------

def _base_args(kind: str, field_args: dict | None) -> dict:
    defaults = {
        "uniform": {"solidity": 0.35},
        "terrain": {"solidity": 0.55, "surface": 0.0, "relief": 20.0},
        "caverns": {"solidity": 0.30, "floor": -28.0, "ceiling": 28.0},
        "islands": {"solidity": 0.55, "plane": 0.0, "falloff": 26.0},
        "spires": {"solidity": 0.35, "floor": -30.0, "height": 40.0},
        "plateaus": {"solidity": 0.85, "floor": 0.0, "relief": 5.0,
                     "terrace": 2.0},
    }[kind]
    out = dict(defaults)
    out.update(field_args or {})
    return out


def _variants(kind: str, a: dict) -> list[Biome]:
    """Regional parameter variants of ``kind`` around base args ``a``."""
    if kind == "uniform":
        return [
            Biome("dense", kind, {**a, "solidity": min(0.98, a["solidity"] * 1.35)}),
            Biome("sparse", kind, {**a, "solidity": max(0.02, a["solidity"] * 0.65)}),
        ]
    if kind == "terrain":
        return [
            Biome("plains", kind, {**a, "surface": a["surface"] - 6.0,
                                   "relief": a["relief"] * 0.45}),
            Biome("hills", kind, dict(a)),
            Biome("highlands", kind, {**a, "surface": a["surface"] + 9.0,
                                      "relief": a["relief"] * 1.25,
                                      "solidity": min(0.98, a["solidity"] * 1.05)}),
        ]
    if kind == "caverns":
        mid = (a["floor"] + a["ceiling"]) * 0.5
        half = (a["ceiling"] - a["floor"]) * 0.5
        return [
            Biome("upper", kind, {**a, "floor": mid + 14.0 - half * 0.9,
                                  "ceiling": mid + 14.0 + half * 0.9}),
            Biome("lower", kind, {**a, "floor": mid - 14.0 - half * 1.1,
                                  "ceiling": mid - 14.0 + half * 1.1}),
            Biome("wide", kind, {**a, "floor": mid - half * 1.35,
                                 "ceiling": mid + half * 1.35}),
            Biome("narrow", kind, {**a, "floor": mid - half * 0.7,
                                   "ceiling": mid + half * 0.7}),
        ]
    if kind == "islands":
        return [
            Biome("high", kind, {**a, "plane": a["plane"] + 14.0,
                                 "falloff": a["falloff"] * 0.8}),
            Biome("low", kind, {**a, "plane": a["plane"] - 14.0,
                                "falloff": a["falloff"] * 1.25}),
            Biome("dense", kind, {**a, "falloff": a["falloff"] * 0.7,
                                  "solidity": min(0.98, a["solidity"] * 1.1)}),
            Biome("wispy", kind, {**a, "falloff": a["falloff"] * 1.4,
                                  "solidity": max(0.02, a["solidity"] * 0.85)}),
        ]
    if kind == "spires":
        return [
            Biome("tall", kind, {**a, "floor": a["floor"] - 6.0,
                                 "height": a["height"] * 1.4,
                                 "solidity": max(0.02, a["solidity"] * 0.85)}),
            Biome("short", kind, {**a, "floor": a["floor"] + 4.0,
                                  "height": a["height"] * 0.65,
                                  "solidity": min(0.98, a["solidity"] * 1.15)}),
            Biome("broad", kind, {**a, "height": a["height"] * 0.9,
                                  "solidity": min(0.98, a["solidity"] * 1.2)}),
        ]
    if kind == "plateaus":
        return [
            Biome("flat", kind, {**a, "relief": a["relief"] * 0.45,
                                 "terrace": max(1.0, a["terrace"])}),
            Biome("terraced", kind, dict(a)),
            Biome("rugged", kind, {**a, "relief": a["relief"] * 1.5,
                                   "terrace": a["terrace"] * 1.5}),
            Biome("high", kind, {**a, "floor": a["floor"] + 6.0,
                                 "relief": a["relief"] * 0.8}),
        ]
    return [Biome("base", kind, dict(a))]


MIXED_KINDS = ("caverns", "islands", "terrain", "spires", "plateaus")


def _mixed_variants(field_args: dict | None) -> list[Biome]:
    """The ``mixed`` field: one biome per terrain family."""
    return [Biome(kind, kind, _base_args(kind, field_args))
            for kind in MIXED_KINDS]


def biomes_for(kind: str, field_args: dict | None = None) -> tuple[Biome, ...]:
    """Regional variants for density field ``kind`` (empty if unknown)."""
    from .density import FIELDS
    if kind not in FIELDS:
        return ()
    if kind == "mixed":
        return tuple(_mixed_variants(field_args))
    return tuple(_variants(kind, _base_args(kind, field_args)))


# ---------------------------------------------------------------------------
# Smooth biome weights
# ---------------------------------------------------------------------------

def _mix_int(v: int) -> int:
    v &= M64
    v ^= v >> 33
    v = (v * 0xFF51AFD7ED558CCD) & M64
    v ^= v >> 33
    v = (v * 0xC4CEB9FE1A85EC53) & M64
    v ^= v >> 33
    return v


def _biome_seed(seed: int, index: int, salt: int = 0) -> int:
    h = (int(seed) & M64) ^ ((index + 1) * 0x9E3779B97F4A7C15) ^ salt
    return _mix_int(h)


def biome_weights(kind: str, cx: int, cy: int, cz: int,
                  nx: int, ny: int, nz: int, *,
                  seed: int = 0, field_args: dict | None = None
                  ) -> tuple[tuple[Biome, ...], list[np.ndarray]]:
    """Smooth per-voxel weights of the biomes of ``kind``.

    Returns ``(biomes, weights)`` where each weight array has the shape
    ``(nx*16, ny*16, nz*16)`` and the weights sum to one at every voxel.
    """
    specs = biomes_for(kind, field_args)
    if not specs:
        return (), []
    x, y, z = _voxel_coords(cx, cy, cz, nx, ny, nz)
    if len(specs) == 1:
        return specs, [np.ones((nx * CELLS, ny * CELLS, nz * CELLS),
                               dtype=np.float64)]

    # Warp the lookup coordinates so biome borders are organic, not grid-aligned.
    wx = x + (_noise3(x, y, z, BIOME_SCALE * 1.9,
                      _biome_seed(seed, 0, 0x11)) - 0.5) * 2.0 * BIOME_WARP
    wy = y + (_noise3(x, y, z, BIOME_SCALE * 1.9,
                      _biome_seed(seed, 0, 0x22)) - 0.5) * 2.0 * BIOME_WARP
    wz = z + (_noise3(x, y, z, BIOME_SCALE * 1.9,
                      _biome_seed(seed, 0, 0x33)) - 0.5) * 2.0 * BIOME_WARP
    raw = np.stack([
        _noise3(wx, wy, wz, BIOME_SCALE,
                _biome_seed(seed, i + 1, 0x44)) + np.log(max(b.weight, 1e-6))
        for i, b in enumerate(specs)
    ])
    raw -= raw.max(axis=0, keepdims=True)
    temperature = (BIOME_MIXED_TEMPERATURE if kind == "mixed"
                   else BIOME_TEMPERATURE)
    w = np.exp(raw / temperature)
    w /= w.sum(axis=0, keepdims=True)
    return specs, [w[i] for i in range(len(specs))]


def dominant(kind: str, x: int, y: int, z: int, *, seed: int = 0,
             field_args: dict | None = None) -> str | None:
    """Name of the dominant biome at one world voxel (debug/tests)."""
    specs, weights = biome_weights(kind, x // CELLS, y // CELLS, z // CELLS,
                                   1, 1, 1, seed=seed, field_args=field_args)
    if not specs:
        return None
    ix = x - (x // CELLS) * CELLS
    iy = y - (y // CELLS) * CELLS
    iz = z - (z // CELLS) * CELLS
    vals = [float(w[ix, iy, iz]) for w in weights]
    return specs[int(np.argmax(vals))].name
