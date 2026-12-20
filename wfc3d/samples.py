"""Sample volumes that the tilesets are *learned* from ("overlapping" WFC, N=2).

A sample is a small periodic voxel volume.  Its 2x2x2 patterns become the tiles
of a tileset, so the tileset inherits the local structure of the sample.  The
sample is exactly tileable, hence the extracted patterns are mutually compatible
and the tileset never contradicts itself.

Everything here runs on the host, once per preset; the generation itself runs on
the GPC.
"""
from __future__ import annotations

import numpy as np

M64 = (1 << 64) - 1

AIR, STONE, DIRT, GRASS, SNOW, MOSS = 0, 1, 2, 3, 4, 5
BARK, LEAF = 7, 8


# ---------------------------------------------------------------------------
# Periodic value noise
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
         + np.uint64((int(seed) * 0x27D4EB2F165667C5) & M64))
    return (_mix(h) >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))


def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def periodic_noise(n: int, lattice: int, seed: int, octaves: int = 3,
                   persistence: float = 0.5) -> np.ndarray:
    """Periodic fractal value noise on an ``n^3`` grid, values in [0, 1).

    Octaves whose lattice does not divide ``n`` are skipped, so the field is
    exactly tileable.
    """
    acc = np.zeros((n, n, n))
    norm, amp = 0.0, 1.0
    for octave in range(octaves):
        L = lattice * (2 ** octave)
        if L > n or n % L:
            continue
        u = np.arange(n, dtype=np.float64) * (L / n)
        i0 = np.floor(u).astype(np.int64) % L
        frac = _fade(u - np.floor(u))
        c = {}
        for a in (0, 1):
            for b in (0, 1):
                for d in (0, 1):
                    c[(a, b, d)] = _hash(((i0 + a) % L)[:, None, None],
                                         ((i0 + b) % L)[None, :, None],
                                         ((i0 + d) % L)[None, None, :],
                                         seed + 128 * octave)
        tx, ty, tz = frac[:, None, None], frac[None, :, None], frac[None, None, :]
        lerp = lambda p, q, w: p + (q - p) * w
        x00 = lerp(c[(0, 0, 0)], c[(1, 0, 0)], tx)
        x10 = lerp(c[(0, 1, 0)], c[(1, 1, 0)], tx)
        x01 = lerp(c[(0, 0, 1)], c[(1, 0, 1)], tx)
        x11 = lerp(c[(0, 1, 1)], c[(1, 1, 1)], tx)
        acc += amp * lerp(lerp(x00, x10, ty), lerp(x01, x11, ty), tz)
        norm += amp
        amp *= persistence
    return acc / norm


# ---------------------------------------------------------------------------
# Labelling: grass on the surface, dirt below it, stone in the core
# ---------------------------------------------------------------------------

def _finish(occ: np.ndarray) -> np.ndarray:
    """Turn an occupancy mask into a labelled volume.

    The label depends on the distance to the nearest air voxel above, so the
    surface of every structure gets grass, the shell dirt and the core stone.
    The distance wraps in y, which keeps the sample tileable.
    """
    vol = np.zeros(occ.shape, dtype=np.uint8)
    depth = np.zeros(occ.shape, np.int32)
    run = np.zeros((occ.shape[0], occ.shape[2]), np.int32)
    for _ in range(2):                    # the second pass closes the y seam
        for y in range(occ.shape[1] - 1, -1, -1):
            run = np.where(occ[:, y, :], run + 1, 0)
            depth[:, y, :] = np.maximum(depth[:, y, :], np.where(occ[:, y, :], run, 0))
    vol[occ] = STONE
    vol[occ & (depth <= 1)] = GRASS
    vol[occ & (depth > 1) & (depth <= 3)] = DIRT
    return vol


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------

def sample_caves(n=24, *, lattice=3, seed=7, threshold=0.52, octaves=3):
    """A rock body perforated by tunnels."""
    return _finish(periodic_noise(n, lattice, seed, octaves) > threshold)


def sample_islands(n=24, *, lattice=3, seed=5, threshold=0.5, flatten=0.9,
                   octaves=3):
    """Floating blobs: noise attenuated away from the mid-plane."""
    v = periodic_noise(n, lattice, seed, octaves)
    ys = np.linspace(-1.0, 1.0, n).reshape(1, -1, 1)
    return _finish(v - flatten * ys ** 2 > threshold)


def sample_terrain(n=24, *, lattice=3, seed=3, surface=0.55, relief=0.30,
                   octaves=3):
    """Ground below a wavy surface line, open air above."""
    v = periodic_noise(n, lattice, seed, octaves)
    ys = np.linspace(0.0, 1.0, n).reshape(1, -1, 1)
    return _finish(ys < surface + (v - 0.5) * 2.0 * relief)


def sample_spires(n=24, *, lattice=3, seed=13, ridge=0.72, octaves=3):
    """Thin vertical structures fading out with height."""
    v = periodic_noise(n, lattice, seed, octaves)
    r = 1.0 - np.abs(v - 0.5) * 2.0
    ys = np.linspace(0.0, 1.0, n).reshape(1, -1, 1)
    return _finish((r > ridge) & (ys < 0.35 + 0.65 * r))


def sample_arches(n=24, *, lattice=3, seed=21, threshold=0.5, width=0.10,
                  octaves=3):
    """Thin sheets with holes: arches, bridges, cave ceilings."""
    v = periodic_noise(n, lattice, seed, octaves)
    ys = np.linspace(0.0, 1.0, n).reshape(1, -1, 1)
    sheet = threshold + 0.18 * np.sin(ys * 6.2831 * 2.0 + v * 5.0)
    return _finish(np.abs(v - sheet) < width)


def sample_grove(n=24, *, lattice=4, seed=31, surface=0.50, relief=0.22,
                 terrace=2, octaves=2):
    """Terraced mossy/stone plateaus for the grove world.

    Flat-topped stepped plateaus with a single grass layer over cool blue-slate
    stone (no dirt band, so stacked tiles never form green/dark zebra stripes).
    The sweeping overhead branch/vine canopy is generated directly on the GPC
    by ``canopy.hxx`` (``canopy_mask`` handler).
    """
    v = periodic_noise(n, lattice, seed, octaves)
    h = np.round((surface + (v[:, 0, :] - 0.5) * 2.0 * relief) * n / terrace) * terrace
    y = np.arange(n, dtype=np.int32).reshape(1, -1, 1)
    occ = y < h[:, None, :]
    vol = np.zeros((n, n, n), dtype=np.uint8)
    vol[occ] = STONE
    vol[occ & (y == (h[:, None, :] - 1))] = GRASS
    return vol


SAMPLE_BUILDERS = {
    "caves": sample_caves,
    "islands": sample_islands,
    "terrain": sample_terrain,
    "spires": sample_spires,
    "arches": sample_arches,
    "grove": sample_grove,
}


def make_sample(kind: str, **kw) -> np.ndarray:
    try:
        fn = SAMPLE_BUILDERS[kind]
    except KeyError:
        raise KeyError(f"unknown sample {kind!r}; "
                       f"available: {', '.join(sorted(SAMPLE_BUILDERS))}") from None
    return fn(**kw)


GLYPH = " .:-=+*#%@"


def show_slice(vol: np.ndarray, axis: int = 2) -> str:
    """ASCII preview of the middle slice perpendicular to ``axis``."""
    plane = np.take(vol, vol.shape[axis] // 2, axis=axis)
    return "\n".join("".join(GLYPH[min(9, int(v))] if v else "." for v in row)
                     for row in plane.T[::-1])


# ---------------------------------------------------------------------------
# Preset look-and-feel (palette, atmosphere, tileset curation)
# ---------------------------------------------------------------------------

GROVE_PALETTE = {
    0: (0, 0, 0),
    1: (68, 92, 108),       # stone: cool blue-slate
    2: (52, 66, 62),        # dirt: dark mossy soil
    3: (72, 148, 78),       # grass: lush cool green
    4: (198, 214, 222),     # snow / chalk
    5: (62, 108, 86),       # moss: deep forest moss
    6: (178, 146, 100),     # sand
    7: (42, 66, 76),        # bark: dark teal-slate vine
    8: (54, 112, 78),       # leaf / mossy green
}

GROVE_ENV = {
    "sky": [0.76, 0.90, 0.94],
    "fogColor": [0.56, 0.76, 0.82],
    "fogNear": 10.0,
    "fogFar": 72.0,
    "mistLevel": -6.0,
    "mistHeight": 14.0,
    "mistStrength": 0.45,
    "voxelScale": 0.5,
    "drawDistance": 9,
}


def _grove_weight(tile, count):
    """Keep open air strongly dominant at low density and solid stone at high."""
    if tile.fill == 0:
        return float(count) * 5000.0
    if tile.fill == 8:
        return float(count) * 40.0
    if tile.fill <= 3:
        return float(count) * 0.2
    return float(count)


PRESET_OPTIONS = {
    "grove": {
        "palette": GROVE_PALETTE,
        "env": GROVE_ENV,
        "prior_sharpness": 18.0,
        "weight_adjust": _grove_weight,
        "limit": 62,
    },
}
