"""Bit-exact CPU mirror of ``kernel/sw-kernel/src/canopy.hxx``.

Computes the deterministic 3D sweeping branch/vine canopy overlay for a
16x16x16 chunk using the exact same integer LUT and fixed-point arithmetic as
the GPC kernel.  Output is packed at 2 bits per voxel in 128 uint64 words
(0=empty, 1=bark, 2=moss), or unpacked to a (16, 16, 16) uint8 material array
using ``BARK`` (7) and ``MOSS`` (5).
"""
from __future__ import annotations

import numpy as np

from .samples import BARK, MOSS

PERIOD = 96
CHUNK_VOX = 16
MASK_WORDS = 128

_SIN64 = (
       0,   100,   200,   297,   392,   483,   569,   650,
     724,   792,   851,   903,   946,   980,  1004,  1019,
    1024,  1019,  1004,   980,   946,   903,   851,   792,
     724,   650,   569,   483,   392,   297,   200,   100,
       0,  -100,  -200,  -297,  -392,  -483,  -569,  -650,
    -724,  -792,  -851,  -903,  -946,  -980, -1004, -1019,
   -1024, -1019, -1004,  -980,  -946,  -903,  -851,  -792,
    -724,  -650,  -569,  -483,  -392,  -297,  -200,  -100,
)

# (c0, y0, ac, ay, k, ph, rad_q4, y_ph, r_ph, r_mod)
_ARCHES_X = (
    (16, 18, 18, 14, 1,   8, 45, 20, 29, 225),
    (52, 24, 20, 15, 1,  86, 40, 20, 29, 225),
    (82, 15, 16, 12, 1, 163, 35, 20, 29, 225),
    (34, 28, 15, 11, 2,  45, 30, 20, 29, 200),
    (68, 20, 14, 13, 2, 134, 29, 20, 29, 200),
)

_ARCHES_Z = (
    (18, 20, 16, 15, 1,  33, 46, 16, 49, 205),
    (54, 26, 19, 14, 1, 110, 40, 16, 49, 205),
    (80, 14, 14, 12, 1, 200, 34, 16, 49, 205),
    (36, 22, 17, 12, 2,  65, 30, 16, 49, 190),
    (70, 30, 12, 10, 2, 155, 27, 16, 49, 190),
)

# (tx, tz, y_min, y_max, rad_q4, amp_q4, ph)
_TRUNKS = (
    (18, 16, -12, 34, 42, 48,   0),
    (54, 52, -12, 42, 48, 61,  73),
    (82, 28, -12, 36, 38, 45, 126),
    (32, 74, -12, 38, 42, 51, 183),
)

_LUT_NP = np.asarray(_SIN64, dtype=np.int32)


def _cdiv(a, b: int):
    """Integer division truncating toward zero (matches C ``/``)."""
    return np.trunc(a / b).astype(np.int32) if isinstance(a, np.ndarray) else int(a / b)


def _sin256(p):
    pm = p & 255
    i = pm >> 2
    f = pm & 3
    a = _LUT_NP[i & 63]
    b = _LUT_NP[(i + 1) & 63]
    return a + (((b - a) * f) >> 2)


def _cos256(p):
    return _sin256(p + 64)


def _wrap_p(d):
    half = PERIOD // 2
    return ((d + half) % PERIOD) - half


def _phase_p(coord, k: int, ph_off: int):
    return (_cdiv(coord * k * 256, PERIOD) + ph_off) & 255


def compute_codes(cx: int, cy: int, cz: int, seed: int) -> np.ndarray:
    """Return (16, 16, 16) uint8 overlay codes: 0=empty, 1=bark, 2=moss."""
    ph0 = int(((int(seed) & 0xFFFFFFFFFFFFFFFF) * 2654435761) & 0xFFFFFFFFFFFFFFFF) >> 24
    ph0 &= 255

    wx = (int(cx) * CHUNK_VOX + np.arange(CHUNK_VOX, dtype=np.int32))[:, None, None]
    wy = (int(cy) * CHUNK_VOX + np.arange(CHUNK_VOX, dtype=np.int32)).reshape(1, -1, 1)
    wz = (int(cz) * CHUNK_VOX + np.arange(CHUNK_VOX, dtype=np.int32))[None, None, :]

    hit = np.zeros((CHUNK_VOX, CHUNK_VOX, CHUNK_VOX), dtype=bool)

    x1 = wx[:, 0, 0]
    for c0, y0, ac, ay, k, ph, rad_q4, y_ph, r_ph, r_mod in _ARCHES_X:
        ang = _phase_p(x1, k, ph + ph0)
        zc = (c0 + ((ac * _sin256(ang)) >> 10))[:, None, None]
        yc = (y0 + ((ay * _sin256(ang + y_ph)) >> 10))[:, None, None]
        rq4 = (rad_q4 * (1024 + ((r_mod * _sin256(ang * 3 + r_ph)) >> 10))) >> 10
        r2 = ((rq4 * rq4) >> 8)[:, None, None]
        dz = _wrap_p(wz - zc)
        dy = wy - yc
        hit |= (dz * dz + dy * dy) <= r2

    z1 = wz[0, 0, :]
    for c0, y0, ac, ay, k, ph, rad_q4, y_ph, r_ph, r_mod in _ARCHES_Z:
        ang = _phase_p(z1, k, ph + ph0)
        xc = (c0 + ((ac * _sin256(ang)) >> 10))[None, None, :]
        yc = (y0 + ((ay * _sin256(ang + y_ph)) >> 10))[None, None, :]
        rq4 = (rad_q4 * (1024 + ((r_mod * _sin256(ang * 3 + r_ph)) >> 10))) >> 10
        r2 = ((rq4 * rq4) >> 8)[None, None, :]
        dx = _wrap_p(wx - xc)
        dy = wy - yc
        hit |= (dx * dx + dy * dy) <= r2

    y1 = wy[0, :, 0]
    for tx, tz, y_min, y_max, rad_q4, amp_q4, ph in _TRUNKS:
        ymask = ((y1 > y_min) & (y1 < y_max)).reshape(1, -1, 1)
        if not ymask.any():
            continue
        pyx = (_cdiv(y1 * 256, 52) + ph + ph0) & 255
        pyz = (_cdiv(y1 * 256, 60) + ph + ph0) & 255
        xc = (tx + ((amp_q4 * _sin256(pyx)) >> 14)).reshape(1, -1, 1)
        zc = (tz + ((amp_q4 * _cos256(pyz)) >> 14)).reshape(1, -1, 1)
        flare = np.where(y1 < 6, 1024 + np.minimum(6 - y1, 10) * 36, 1024)
        rq4 = (rad_q4 * flare) >> 10
        r2 = ((rq4 * rq4) >> 8).reshape(1, -1, 1)
        dx = _wrap_p(wx - xc)
        dz = _wrap_p(wz - zc)
        hit |= ymask & ((dx * dx + dz * dz) <= r2)

    codes = np.zeros((CHUNK_VOX, CHUNK_VOX, CHUNK_VOX), dtype=np.uint8)
    if hit.any():
        h = _sin256(wx * 22 + wy * 30 + wz * 38 + ph0)
        codes[hit] = np.where(h[hit] > 460, 2, 1).astype(np.uint8)
    return codes


def pack_mask(codes: np.ndarray) -> np.ndarray:
    """Pack (16, 16, 16) uint8 codes (0..3) into 128 uint64 words."""
    flat = np.asarray(codes, dtype=np.uint64).reshape(MASK_WORDS, 32)
    shifts = (np.arange(32, dtype=np.uint64) * 2)[None, :]
    return np.bitwise_or.reduce(flat << shifts, axis=1)


def unpack_mask(words: np.ndarray) -> np.ndarray:
    """Unpack 128 uint64 words into (16, 16, 16) uint8 codes (0..3)."""
    w = np.asarray(words, dtype=np.uint64).reshape(MASK_WORDS, 1)
    shifts = (np.arange(32, dtype=np.uint64) * 2)[None, :]
    return ((w >> shifts) & np.uint64(3)).astype(np.uint8).reshape(CHUNK_VOX, CHUNK_VOX, CHUNK_VOX)


def codes_to_materials(codes: np.ndarray) -> np.ndarray:
    """Map overlay codes (0=empty, 1=bark, 2=moss) to voxel material ids."""
    lut = np.array([0, BARK, MOSS, 0], dtype=np.uint8)
    return lut[np.asarray(codes, dtype=np.uint8)]


def apply_overlay(vox: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Overlay canopy materials wherever WFC voxels are empty (air)."""
    out = np.array(vox, dtype=np.uint8, copy=True)
    mats = codes_to_materials(codes)
    mask = (out == 0) & (mats != 0)
    out[mask] = mats[mask]
    return out
