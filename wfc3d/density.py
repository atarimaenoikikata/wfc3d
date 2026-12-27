"""Target fill fraction per lattice cell: the "shape" the WFC texture follows.

WFC alone samples the tileset with no notion of place, so the output is a
stationary texture.  A *soft* constraint fixes that: every cell gets a target
fill fraction in [0, 1] and the collapse prefers tiles whose fill fraction
matches it.  The host decides the shape (a few arithmetic operations on array
indices), the GPC solves the constraints.

Positions are world voxel coordinates, so a chunk can be evaluated in isolation
and the world stays infinite in all directions.
"""
from __future__ import annotations

import numpy as np

from . import reference as rf

LO, HI = 0.02, 0.98      # density limits; tile fills are k/8
CELLS = 16               # voxels per chunk side


def _spread(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64)


def _stretch(d):
    return LO + (HI - LO) * np.clip(d, 0.0, 1.0)


def uniform(cx, cy, cz, nx, ny, nz, *, solidity=0.35, **_):
    """Constant target: ``solidity`` is the fraction of occupied voxels."""
    return np.full((nx * CELLS, ny * CELLS, nz * CELLS), _stretch(solidity))


def terrain(cx, cy, cz, nx, ny, nz, *, solidity=0.55, surface=0.0, relief=20.0, **_):
    """Dense below a gently varying surface line, open air above."""
    x = _spread(nx * CELLS) + cx * CELLS
    y = (_spread(ny * CELLS) + cy * CELLS).reshape(1, -1, 1)
    z = _spread(nz * CELLS) + cz * CELLS
    h = surface + relief * (np.sin(x / 37.0)[:, None, None]
                            + np.sin(z / 53.0 + 1.3)[None, None, :]) * 0.5
    body = np.clip((h - y) / 6.0 + 0.5, 0.0, 1.0)
    return _stretch(solidity + (0.98 - solidity) * body - (1.0 - body) * solidity * 0.9)


def caverns(cx, cy, cz, nx, ny, nz, *, solidity=0.30, floor=-28.0, ceiling=28.0, **_):
    """A slab of rock with open space above and below: caves and overhangs."""
    y = (_spread(ny * CELLS) + cy * CELLS).reshape(1, -1, 1)
    band = np.clip(1.0 - np.abs(y - (floor + ceiling) / 2.0) / ((ceiling - floor) / 2.0), 0.0, 1.0)
    return _stretch(solidity * (0.25 + 0.75 * band))


def islands(cx, cy, cz, nx, ny, nz, *, solidity=0.55, plane=0.0, falloff=26.0, **_):
    """Solidity concentrated in a horizontal band: floating islands."""
    y = (_spread(ny * CELLS) + cy * CELLS).reshape(1, -1, 1)
    k = np.exp(-((y - plane) / falloff) ** 2)
    return _stretch(solidity * k + 0.03)


def spires(cx, cy, cz, nx, ny, nz, *, solidity=0.35, floor=-30.0, height=40.0, **_):
    """Sparse, taller structures: solidity decays with height above a floor."""
    y = (_spread(ny * CELLS) + cy * CELLS).reshape(1, -1, 1)
    k = np.clip(1.0 - (y - floor) / height, 0.0, 1.0)
    return _stretch(solidity * (0.15 + 0.85 * k))


def _wrap(d, period):
    return (d + period * 0.5) % period - period * 0.5


def plateaus(cx, cy, cz, nx, ny, nz, *, solidity=0.85, floor=0.0, relief=5.0,
             terrace=2.0, **_):
    """Terraced grassy plateaus over misty chasms, with open sky above.

    WFC fills the plateaus with organic stone/dirt/grass patterns; the optional
    canopy generation flag overlays the sweeping overhead arches and trunks.
    """
    x = (_spread(nx * CELLS) + cx * CELLS)[:, None, None]
    y = (_spread(ny * CELLS) + cy * CELLS).reshape(1, -1, 1)
    z = (_spread(nz * CELLS) + cz * CELLS)[None, None, :]
    isl = (np.sin(x / 23.0 + 0.4) * np.cos(z / 29.0 - 0.3)
           + 0.45 * np.sin((x + z) / 31.0))
    raw = relief * (np.sin(x / 37.0) + np.sin(z / 43.0 + 1.1)) * 0.5
    top = floor + terrace * np.round(raw / terrace)
    thick = 6.0 + 8.0 * np.clip(isl - 0.05, 0.0, 1.0)
    in_island = np.clip((isl - 0.05) * 6.0, 0.0, 1.0)
    in_slab = np.clip((top - y) / 2.0 + 0.5, 0.0, 1.0) * np.clip((y - (top - thick)) / 2.0 + 0.5, 0.0, 1.0)
    body = in_island * in_slab
    return np.clip(0.025 + float(solidity) * 0.94 * body, 0.0, 1.0)


# Fields whose definition is itself a biome blend; selecting one always
# enables biomes (the server and UI reflect this too).
FORCED_BIOME_FIELDS = frozenset({"mixed"})


def mixed(cx, cy, cz, nx, ny, nz, *, seed=0, **kw):
    """Field that switches between terrain families across biome regions.

    It is always biome-blended regardless of the ``biomes`` flag.
    """
    return field("mixed", cx, cy, cz, nx, ny, nz,
                 seed=seed, biomes=True, **kw)


FIELDS = {
    "uniform": uniform,
    "terrain": terrain,
    "caverns": caverns,
    "islands": islands,
    "spires": spires,
    "plateaus": plateaus,
    "mixed": mixed,
}


def _eval(kind: str, cx, cy, cz, nx, ny, nz, kw: dict) -> np.ndarray:
    fn = FIELDS[kind]
    out = np.asarray(fn(cx, cy, cz, nx, ny, nz, **kw), dtype=np.float64)
    return np.broadcast_to(out, (nx * CELLS, ny * CELLS, nz * CELLS))


def field(kind: str, cx=0, cy=0, cz=0, nx=1, ny=1, nz=1, *,
          seed: int = 0, biomes: bool = False, **kw) -> np.ndarray:
    """Target fill fraction volume of a field block.

    With ``biomes=True`` the field is blended from deterministic 3D biome
    regions (see :mod:`wfc3d.biomes`) using the world ``seed``.  With
    ``biomes=False`` the original single-field path is unchanged.
    """
    if kind not in FIELDS:
        raise KeyError(f"unknown density field {kind!r}; "
                       f"available: {', '.join(sorted(FIELDS))}") from None
    if kind in FORCED_BIOME_FIELDS:
        biomes = True
    if not biomes:
        return _eval(kind, cx, cy, cz, nx, ny, nz, kw)
    from . import biomes as bm
    specs, weights = bm.biome_weights(kind, cx, cy, cz, nx, ny, nz,
                                      seed=seed, field_args=kw)
    if not specs:
        return _eval(kind, cx, cy, cz, nx, ny, nz, kw)
    out = np.zeros((nx * CELLS, ny * CELLS, nz * CELLS), dtype=np.float64)
    for spec, w in zip(specs, weights):
        out += w * _eval(spec.kind, cx, cy, cz, nx, ny, nz, spec.args)
    return out


def chunk_density(field_vol: np.ndarray, cx: int, cy: int, cz: int,
                  origin=(0, 0, 0)) -> np.ndarray:
    """Densities of the 512 cells of chunk ``(cx, cy, cz)`` of a field block."""
    out = np.zeros(rf.NC, dtype=np.float64)
    ox, oy, oz = origin
    for cell, (x, y, z) in enumerate(rf.COORDS):
        out[cell] = field_vol[(cx - ox) * CELLS + x * 2 + 1,
                              (cy - oy) * CELLS + y * 2 + 1,
                              (cz - oz) * CELLS + z * 2 + 1]
    return out
