"""Host-side Morton keys and bit-exact reference for the Morton kernel mode.

World voxels are addressed by a 3D Morton key of 20 bits per axis (60 bits
total), biased by ``MORTON_BIAS`` so negative world coordinates fit in an
unsigned key.  A 16x16x16 chunk is aligned on 16-voxel boundaries, hence its
4096 voxels form a contiguous key range ``[chunk_base, chunk_base + 4096)``.

The reference generators mirror the integer math in the GPC kernel
bit-for-bit; ``scripts/check_morton.py`` validates both the CPU reference and
(optionally) parity with a loaded GPC/emu kernel.
"""
from __future__ import annotations

import numpy as np

MORTON_BITS = 20
MORTON_BIAS = 1 << 19
CHUNK_VOX = 16
CHUNK_VOXELS = CHUNK_VOX ** 3

MORTON_MODES = ("fields", "csg")
MORTON_PRESETS_BY_MODE = {
    "fields": ("hills", "caverns"),
    "csg": ("garden", "spires"),
}
MORTON_PRESET_INDEX = {
    mode: {name: i for i, name in enumerate(names)}
    for mode, names in MORTON_PRESETS_BY_MODE.items()
}

MAT_STONE = 1
MAT_GRASS = 3
MAT_CHALK = 4
MAT_MOSS = 5
MAT_BARK = 7

MASK64 = (1 << 64) - 1
SALT_H = 0x48494C4C53
SALT_STRATA = 0x535452415441
SALT_CAVE = 0x4341564553
SALT_BLOB = 0x424C4F42
SALT_COL = 0x434F4C53


# -- mode / preset helpers ---------------------------------------------------
def morton_presets_for_mode(mode: str) -> tuple[str, ...]:
    try:
        return MORTON_PRESETS_BY_MODE[mode]
    except KeyError:
        raise ValueError(
            f"unknown morton mode {mode!r}; expected one of "
            + ", ".join(MORTON_MODES)
        ) from None


def default_morton_preset(mode: str) -> str:
    return morton_presets_for_mode(mode)[0]


def mode_index(mode: str) -> int:
    try:
        return MORTON_MODES.index(mode)
    except ValueError:
        raise ValueError(
            f"unknown morton mode {mode!r}; expected one of "
            + ", ".join(MORTON_MODES)
        ) from None


def preset_index(mode: str, preset: str) -> int:
    table = MORTON_PRESET_INDEX.get(mode)
    if table is None:
        raise ValueError(
            f"unknown morton mode {mode!r}; expected one of "
            + ", ".join(MORTON_MODES)
        )
    if preset not in table:
        raise ValueError(
            f"unknown morton preset {preset!r} for mode {mode!r}; expected one of "
            + ", ".join(MORTON_PRESETS_BY_MODE[mode])
        )
    return table[preset]


# -- Morton key arithmetic ---------------------------------------------------
def morton3(x: int, y: int, z: int, bits: int = 20) -> int:
    """Interleave unsigned coordinates: bit 3i=x_i, 3i+1=y_i, 3i+2=z_i."""
    if bits < 0:
        raise ValueError("bits must be non-negative")
    limit = 1 << bits
    if not (0 <= x < limit and 0 <= y < limit and 0 <= z < limit):
        raise ValueError(f"coordinates must be in [0, {limit}) for bits={bits}")
    out = 0
    for i in range(bits):
        out |= ((x >> i) & 1) << (3 * i)
        out |= ((y >> i) & 1) << (3 * i + 1)
        out |= ((z >> i) & 1) << (3 * i + 2)
    return out


def voxel_key(wx: int, wy: int, wz: int) -> int:
    lo, hi = -MORTON_BIAS, MORTON_BIAS
    if not (lo <= wx < hi and lo <= wy < hi and lo <= wz < hi):
        raise ValueError(
            f"world coordinates must be in [{lo}, {hi}); got {(wx, wy, wz)}"
        )
    return morton3(wx + MORTON_BIAS, wy + MORTON_BIAS, wz + MORTON_BIAS,
                   MORTON_BITS)


def chunk_base(cx: int, cy: int, cz: int) -> int:
    return voxel_key(int(cx) * CHUNK_VOX, int(cy) * CHUNK_VOX,
                     int(cz) * CHUNK_VOX)


def chunk_range(cx: int, cy: int, cz: int) -> tuple[int, int]:
    base = chunk_base(cx, cy, cz)
    return base, base + CHUNK_VOXELS


def local_morton(lx: int, ly: int, lz: int) -> int:
    return morton3(lx, ly, lz, bits=4)


def unmorton_local(m: int) -> tuple[int, int, int]:
    if not (0 <= m < CHUNK_VOXELS):
        raise ValueError(f"local morton index must be in [0, {CHUNK_VOXELS})")
    lx = ly = lz = 0
    for i in range(4):
        lx |= ((m >> (3 * i)) & 1) << i
        ly |= ((m >> (3 * i + 1)) & 1) << i
        lz |= ((m >> (3 * i + 2)) & 1) << i
    return lx, ly, lz


def decode_voxel_key(key: int) -> tuple[int, int, int]:
    if not (0 <= key < (1 << (3 * MORTON_BITS))):
        raise ValueError("voxel key out of range")
    x = y = z = 0
    for i in range(MORTON_BITS):
        x |= ((key >> (3 * i)) & 1) << i
        y |= ((key >> (3 * i + 1)) & 1) << i
        z |= ((key >> (3 * i + 2)) & 1) << i
    return x - MORTON_BIAS, y - MORTON_BIAS, z - MORTON_BIAS


# -- integer noise / hashing (mirrors kernel) --------------------------------
def _tdiv(a: int, b: int) -> int:
    """Truncating division toward zero for b > 0."""
    if a >= 0:
        return a // b
    return -((-a) // b)


def mix64(x: int) -> int:
    x &= MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & MASK64
    x ^= x >> 31
    return x & MASK64


def hash3(x: int, y: int, z: int, seed: int, salt: int) -> int:
    v = (
        (((x & MASK64) * 0x9E3779B97F4A7C15) & MASK64)
        ^ (((y & MASK64) * 0xC2B2AE3D27D4EB4F) & MASK64)
        ^ (((z & MASK64) * 0x165667B19E3779F9) & MASK64)
        ^ (seed & MASK64)
        ^ (salt & MASK64)
    )
    return mix64(v)


def _hbyte(x: int, y: int, z: int, seed: int, salt: int) -> int:
    return (hash3(x, y, z, seed, salt) >> 32) & 0xFF


def value_noise2(wx: int, wz: int, shift: int, seed: int, salt: int) -> int:
    ix = wx >> shift
    iz = wz >> shift
    mask = (1 << shift) - 1
    fx = ((wx & mask) << 8) >> shift
    fz = ((wz & mask) << 8) >> shift
    h00 = _hbyte(ix, 0, iz, seed, salt)
    h10 = _hbyte(ix + 1, 0, iz, seed, salt)
    h01 = _hbyte(ix, 0, iz + 1, seed, salt)
    h11 = _hbyte(ix + 1, 0, iz + 1, seed, salt)
    a = h00 * (256 - fx) + h10 * fx
    b = h01 * (256 - fx) + h11 * fx
    return (a * (256 - fz) + b * fz) >> 16


def value_noise3(wx: int, wy: int, wz: int, shift: int, seed: int,
                 salt: int) -> int:
    ix = wx >> shift
    iy = wy >> shift
    iz = wz >> shift
    mask = (1 << shift) - 1
    fx = ((wx & mask) << 8) >> shift
    fy = ((wy & mask) << 8) >> shift
    fz = ((wz & mask) << 8) >> shift
    h000 = _hbyte(ix, iy, iz, seed, salt)
    h100 = _hbyte(ix + 1, iy, iz, seed, salt)
    h010 = _hbyte(ix, iy + 1, iz, seed, salt)
    h110 = _hbyte(ix + 1, iy + 1, iz, seed, salt)
    h001 = _hbyte(ix, iy, iz + 1, seed, salt)
    h101 = _hbyte(ix + 1, iy, iz + 1, seed, salt)
    h011 = _hbyte(ix, iy + 1, iz + 1, seed, salt)
    h111 = _hbyte(ix + 1, iy + 1, iz + 1, seed, salt)
    x00 = (h000 * (256 - fx) + h100 * fx) >> 8
    x10 = (h010 * (256 - fx) + h110 * fx) >> 8
    x01 = (h001 * (256 - fx) + h101 * fx) >> 8
    x11 = (h011 * (256 - fx) + h111 * fx) >> 8
    y0 = (x00 * (256 - fy) + x10 * fy) >> 8
    y1 = (x01 * (256 - fy) + x11 * fy) >> 8
    return (y0 * (256 - fz) + y1 * fz) >> 8


def ground_y(wx: int, wz: int, salt: int, amp: int, shift: int, seed: int,
             solidity_q: int) -> int:
    return (
        _tdiv((value_noise2(wx, wz, shift, seed, salt) - 128) * amp, 128)
        + _tdiv(solidity_q - 500, 50)
    )


def strata(wx: int, wy: int, wz: int, seed: int) -> int:
    h = hash3(wx >> 4, wy >> 4, wz >> 4, seed, SALT_STRATA)
    return MAT_CHALK if ((h >> 32) & 7) < 2 else MAT_STONE


# -- reference generators ----------------------------------------------------
def _solidity_q(solidity: float) -> int:
    return max(0, min(1000, int(round(solidity * 1000))))


def _garden_carve(ix: int, iy: int, iz: int, wx: int, wy: int, wz: int,
                  seed: int) -> bool:
    hc = hash3(ix, iy, iz, seed, SALT_CAVE)
    if (hc & 255) >= 32:
        return False
    cx = (ix << 5) + 10 + ((hc >> 8) & 11)
    cy = (iy << 5) + 10 + ((hc >> 16) & 11)
    cz = (iz << 5) + 10 + ((hc >> 24) & 11)
    r = 5 + ((hc >> 32) & 3)
    dx = wx - cx
    dy = wy - cy
    dz = wz - cz
    return dx * dx + dy * dy + dz * dz <= r * r


def _spires_carve(wx: int, wy: int, wz: int, seed: int) -> bool:
    ix = wx >> 5
    iy = wy >> 5
    iz = wz >> 5
    hc = hash3(ix, iy, iz, seed, SALT_CAVE)
    if (hc & 255) >= 24:
        return False
    cx = (ix << 5) + 10 + ((hc >> 8) & 11)
    cy = (iy << 5) + 10 + ((hc >> 16) & 11)
    cz = (iz << 5) + 10 + ((hc >> 24) & 11)
    r = 4 + ((hc >> 32) & 3)
    dx = wx - cx
    dy = wy - cy
    dz = wz - cz
    return dx * dx + dy * dy + dz * dz <= r * r


def _material_hills(wx: int, wy: int, wz: int, seed: int, q: int) -> int:
    gy = ground_y(wx, wz, SALT_H, 24, 6, seed, q)
    if wy > gy:
        return 0
    if wy == gy:
        return MAT_GRASS
    return strata(wx, wy, wz, seed)


def _material_caverns(wx: int, wy: int, wz: int, seed: int, q: int) -> int:
    gy = ground_y(wx, wz, SALT_H, 24, 6, seed, q)
    if wy > gy:
        return 0
    if wy < gy - 1 and value_noise3(wx, wy, wz, 5, seed, SALT_CAVE) > 160 + (q * 64) // 1000:
        return 0
    if wy == gy:
        return MAT_GRASS
    return strata(wx, wy, wz, seed)


def _material_garden(wx: int, wy: int, wz: int, seed: int, q: int) -> int:
    gy = ground_y(wx, wz, SALT_H, 16, 6, seed, q)
    base = strata(wx, wy, wz, seed) if wy <= gy else 0
    top = wy == gy
    detail = 0
    ix = wx >> 5
    iy = wy >> 5
    iz = wz >> 5
    h = hash3(ix, iy, iz, seed, SALT_BLOB)
    if (h & 255) < 40 + q // 20:
        cx = (ix << 5) + 10 + ((h >> 8) & 11)
        cy = (iy << 5) + 10 + ((h >> 16) & 11)
        cz = (iz << 5) + 10 + ((h >> 24) & 11)
        r = 4 + ((h >> 32) & 3)
        dx = wx - cx
        dy = wy - cy
        dz = wz - cz
        if dx * dx + dy * dy + dz * dz <= r * r:
            base = MAT_CHALK
            dy2 = dy + 1
            if dx * dx + dy2 * dy2 + dz * dz > r * r:
                detail = MAT_MOSS
    carve = _garden_carve(ix, iy, iz, wx, wy, wz, seed)
    if carve:
        return 0
    if detail:
        return detail
    if top:
        return MAT_GRASS
    if base:
        return base
    return 0


def _material_spires(wx: int, wy: int, wz: int, seed: int, q: int) -> int:
    gy = ground_y(wx, wz, SALT_H, 12, 6, seed, q)
    base = strata(wx, wy, wz, seed) if wy <= gy else 0
    top = wy == gy
    ix = wx >> 6
    iz = wz >> 6
    h = hash3(ix, 0, iz, seed, SALT_COL)
    if (h & 255) < 64 + q // 10:
        cx = (ix << 6) + 16 + ((h >> 8) & 31)
        cz = (iz << 6) + 16 + ((h >> 16) & 31)
        r = 3 + ((h >> 24) & 3)
        height = 16 + ((h >> 32) & 31)
        base_y = ground_y(cx, cz, SALT_H, 12, 6, seed, q)
        top_y = base_y + height
        dx = wx - cx
        dz = wz - cz
        if dx * dx + dz * dz <= r * r and wy <= top_y:
            base = MAT_STONE
            if wy == top_y:
                top = True
    if _spires_carve(wx, wy, wz, seed):
        return 0
    if top:
        return MAT_GRASS
    if base:
        return base
    return 0


_MATERIAL_FUNCS = {
    ("fields", "hills"): _material_hills,
    ("fields", "caverns"): _material_caverns,
    ("csg", "garden"): _material_garden,
    ("csg", "spires"): _material_spires,
}


def _material_at(wx: int, wy: int, wz: int, mode: str, preset: str,
                 seed: int, q: int) -> int:
    preset_index(mode, preset)  # validate
    return _MATERIAL_FUNCS[(mode, preset)](wx, wy, wz, int(seed), int(q))


def generate_chunk(cx: int, cy: int, cz: int, *, seed: int, mode: str,
                   preset: str, solidity: float) -> np.ndarray:
    """CPU reference generator: (16,16,16) uint8 array indexed [lx,ly,lz]."""
    fn = _MATERIAL_FUNCS.get((mode, preset))
    if fn is None:
        preset_index(mode, preset)  # raises the informative ValueError
        raise ValueError(f"unknown morton mode/preset {(mode, preset)!r}")
    q = _solidity_q(solidity)
    seed = int(seed)
    cx, cy, cz = int(cx), int(cy), int(cz)
    x0, y0, z0 = cx * CHUNK_VOX, cy * CHUNK_VOX, cz * CHUNK_VOX
    vox = np.zeros((CHUNK_VOX, CHUNK_VOX, CHUNK_VOX), dtype=np.uint8)
    for lx in range(CHUNK_VOX):
        wx = x0 + lx
        for ly in range(CHUNK_VOX):
            wy = y0 + ly
            for lz in range(CHUNK_VOX):
                wz = z0 + lz
                vox[lx, ly, lz] = fn(wx, wy, wz, seed, q)
    return vox


def generate_payload(cx: int, cy: int, cz: int, *, seed: int, mode: str,
                     preset: str, solidity: float) -> bytes:
    """Flat bytes in x-major layout x*256 + y*16 + z (renderer order)."""
    vox = generate_chunk(cx, cy, cz, seed=seed, mode=mode, preset=preset,
                         solidity=solidity)
    return np.ascontiguousarray(vox).reshape(-1).tobytes()


# -- kernel wrapper ----------------------------------------------------------
class MortonWorld:
    """Convenience wrapper around the kernel's Morton mode handlers."""

    def __init__(self, kernel, *, seed: int = 1, mode: str = "fields",
                 preset: str | None = None, solidity: float = 0.3):
        if preset is None:
            preset = default_morton_preset(mode)
        self.kernel = kernel
        self.seed = int(seed)
        self.mode = mode
        self.preset = preset
        self.solidity = solidity
        self._mode_idx = mode_index(mode)
        self._preset_idx = preset_index(mode, preset)
        self.last_meta: dict | None = None

    def _solidity_q(self) -> int:
        return int(round(self.solidity * 1000))

    def generate_chunk(self, coords) -> np.ndarray:
        cx, cy, cz = (int(v) for v in coords)
        status, emit_total, final_count, csg_cycles, vox = (
            self.kernel.morton_generate_chunk(
                cx, cy, cz, self.seed, self._mode_idx, self._preset_idx,
                self._solidity_q()))
        if int(status) != 0:
            raise RuntimeError(f"morton_generate_chunk failed with status {int(status)}")
        self.last_meta = {
            "emit_total": int(emit_total),
            "final_count": int(final_count),
            "csg_cycles": int(csg_cycles),
        }
        return np.asarray(vox, dtype=np.uint8).reshape(
            CHUNK_VOX, CHUNK_VOX, CHUNK_VOX)

    def payload(self, coords) -> bytes:
        vox = self.generate_chunk(coords)
        return np.ascontiguousarray(vox).reshape(-1).tobytes()

    def emit_chunk(self, coords) -> dict:
        cx, cy, cz = (int(v) for v in coords)
        status, base, top, carve, detail = self.kernel.morton_emit_chunk(
            cx, cy, cz, self.seed, self._mode_idx, self._preset_idx,
            self._solidity_q())
        return {
            "status": int(status),
            "base": int(base),
            "top": int(top),
            "carve": int(carve),
            "detail": int(detail),
        }

    def extract_chunk(self, coords, struct: int = 6) -> np.ndarray:
        cx, cy, cz = (int(v) for v in coords)
        status, _found, vox = self.kernel.morton_extract_chunk(
            int(struct), cx, cy, cz)
        if int(status) != 0:
            raise RuntimeError(f"morton_extract_chunk failed with status {int(status)}")
        return np.asarray(vox, dtype=np.uint8).reshape(
            CHUNK_VOX, CHUNK_VOX, CHUNK_VOX)

    def clear(self):
        return self.kernel.layer_clear(0)

    def stats(self):
        return self.kernel.layer_stats()

    def close(self):
        return self.kernel.close()
