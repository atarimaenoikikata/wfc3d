#ifndef WFC3D_MORTON_HXX_
#define WFC3D_MORTON_HXX_

// ---------------------------------------------------------------------------
// Morton-keyed voxel world generation (structures 2..7).
//
// Same sparse layers as layers.hxx, but keys are 60-bit Morton codes:
//   key = spread20(wx + 2^19) | (spread20(wy + 2^19) << 1)
//       | (spread20(wz + 2^19) << 2)
// where spread20 places bit i of a 20-bit coordinate at key bit 3i.
// A 16^3 chunk at (cx,cy,cz) covers [base, base + 0x1000); the low 12 bits
// are interleave12(lx,ly,lz).  Values hold the material id in the low byte.
//
// Geometry is a deterministic integer-only function of world coordinates,
// seed, mode/preset and solidity_q.  It is shared bit-for-bit with the host
// library (wfc3d/morton.py).
// ---------------------------------------------------------------------------

#include <string.h>
#include "layers.hxx"

namespace morton {

static const uint64_t SALT_H      = 0x48494c4c53ull;    // "HILLS"
static const uint64_t SALT_STRATA = 0x535452415441ull;  // "STRATA"
static const uint64_t SALT_CAVE   = 0x4341564553ull;    // "CAVES"
static const uint64_t SALT_BLOB   = 0x424c4f42ull;      // "BLOB"
static const uint64_t SALT_COL    = 0x434f4c53ull;      // "COLS"

static const int64_t KEY_BIAS = 1ll << 19;

// Chunk coordinates are 20-bit voxel coordinates / 16.
static inline bool valid_chunk(int64_t cx, int64_t cy, int64_t cz) {
    return cx >= -32768 && cx <= 32767 &&
           cy >= -32768 && cy <= 32767 &&
           cz >= -32768 && cz <= 32767;
}

static inline uint64_t spread20(uint64_t v) {
    v &= 0xFFFFFull;
    uint64_t r = 0;
    for (int i = 0; i < 20; ++i)
        r |= ((v >> i) & 1ull) << (3 * i);
    return r;
}

static inline uint64_t interleave12(uint32_t lx, uint32_t ly, uint32_t lz) {
    uint64_t r = 0;
    for (int i = 0; i < 4; ++i) {
        r |= ((uint64_t)((lx >> i) & 1u)) << (3 * i);
        r |= ((uint64_t)((ly >> i) & 1u)) << (3 * i + 1);
        r |= ((uint64_t)((lz >> i) & 1u)) << (3 * i + 2);
    }
    return r;
}

static inline uint64_t chunk_base(int64_t cx, int64_t cy, int64_t cz) {
    const uint64_t wx = (uint64_t)(cx * 16 + KEY_BIAS);
    const uint64_t wy = (uint64_t)(cy * 16 + KEY_BIAS);
    const uint64_t wz = (uint64_t)(cz * 16 + KEY_BIAS);
    return spread20(wx) | (spread20(wy) << 1) | (spread20(wz) << 2);
}

// --- deterministic hashing / value noise (mirrors wfc3d/morton.py) ---------
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static inline uint64_t hash3(int64_t x, int64_t y, int64_t z,
                             uint64_t seed, uint64_t salt) {
    uint64_t h = (uint64_t)x * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)y * 0xC2B2AE3D27D4EB4Full;
    h ^= (uint64_t)z * 0x165667B19E3779F9ull;
    h ^= seed ^ salt;
    return mix64(h);
}

static inline int64_t hbyte(int64_t x, int64_t y, int64_t z,
                            uint64_t seed, uint64_t salt) {
    return (int64_t)((hash3(x, y, z, seed, salt) >> 32) & 0xFFull);
}

static inline int64_t value_noise2(int64_t wx, int64_t wz, int shift,
                                   uint64_t seed, uint64_t salt) {
    const int64_t ix = wx >> shift;
    const int64_t iz = wz >> shift;
    const int64_t mask = (1ll << shift) - 1;
    const int64_t fx = ((wx & mask) << 8) >> shift;
    const int64_t fz = ((wz & mask) << 8) >> shift;
    const int64_t h00 = hbyte(ix, 0, iz, seed, salt);
    const int64_t h10 = hbyte(ix + 1, 0, iz, seed, salt);
    const int64_t h01 = hbyte(ix, 0, iz + 1, seed, salt);
    const int64_t h11 = hbyte(ix + 1, 0, iz + 1, seed, salt);
    const int64_t a = h00 * (256 - fx) + h10 * fx;
    const int64_t b = h01 * (256 - fx) + h11 * fx;
    return (a * (256 - fz) + b * fz) >> 16;
}

static inline int64_t value_noise3(int64_t wx, int64_t wy, int64_t wz,
                                   int shift, uint64_t seed, uint64_t salt) {
    const int64_t ix = wx >> shift;
    const int64_t iy = wy >> shift;
    const int64_t iz = wz >> shift;
    const int64_t mask = (1ll << shift) - 1;
    const int64_t fx = ((wx & mask) << 8) >> shift;
    const int64_t fy = ((wy & mask) << 8) >> shift;
    const int64_t fz = ((wz & mask) << 8) >> shift;
    const int64_t c000 = hbyte(ix, iy, iz, seed, salt);
    const int64_t c100 = hbyte(ix + 1, iy, iz, seed, salt);
    const int64_t c010 = hbyte(ix, iy + 1, iz, seed, salt);
    const int64_t c110 = hbyte(ix + 1, iy + 1, iz, seed, salt);
    const int64_t c001 = hbyte(ix, iy, iz + 1, seed, salt);
    const int64_t c101 = hbyte(ix + 1, iy, iz + 1, seed, salt);
    const int64_t c011 = hbyte(ix, iy + 1, iz + 1, seed, salt);
    const int64_t c111 = hbyte(ix + 1, iy + 1, iz + 1, seed, salt);
    const int64_t vx00 = (c000 * (256 - fx) + c100 * fx) >> 8;
    const int64_t vx10 = (c010 * (256 - fx) + c110 * fx) >> 8;
    const int64_t vx01 = (c001 * (256 - fx) + c101 * fx) >> 8;
    const int64_t vx11 = (c011 * (256 - fx) + c111 * fx) >> 8;
    const int64_t vy0 = (vx00 * (256 - fy) + vx10 * fy) >> 8;
    const int64_t vy1 = (vx01 * (256 - fy) + vx11 * fy) >> 8;
    return (vy0 * (256 - fz) + vy1 * fz) >> 8;
}

static inline int64_t ground_y(int64_t wx, int64_t wz, uint64_t salt,
                               int64_t amp, int shift, uint64_t seed,
                               int64_t solidity_q) {
    const int64_t n = value_noise2(wx, wz, shift, seed, salt) - 128;
    return (n * amp) / 128 + (solidity_q - 500) / 50;
}

static inline uint8_t strata(int64_t wx, int64_t wy, int64_t wz,
                             uint64_t seed) {
    const uint64_t h = hash3(wx >> 4, wy >> 4, wz >> 4, seed, SALT_STRATA);
    return (((h >> 32) & 7ull) < 2) ? layers::MAT_CHALK : layers::MAT_STONE;
}

// --- per-voxel geometry ----------------------------------------------------
static inline void eval_voxel(int64_t wx, int64_t wy, int64_t wz,
                              uint64_t seed, uint32_t mode, uint32_t preset,
                              int64_t sq,
                              bool &base_hit, uint8_t &base_mat,
                              bool &top_hit, bool &carve_hit,
                              bool &detail_hit) {
    base_hit = false;
    top_hit = false;
    carve_hit = false;
    detail_hit = false;
    base_mat = layers::MAT_STONE;

    if (mode == 0 && preset == 0) {             // fields / hills
        const int64_t gy = ground_y(wx, wz, SALT_H, 24, 6, seed, sq);
        if (wy <= gy) {
            base_hit = true;
            base_mat = strata(wx, wy, wz, seed);
            if (wy == gy) top_hit = true;
        }
        return;
    }

    if (mode == 0 && preset == 1) {             // fields / caverns
        const int64_t gy = ground_y(wx, wz, SALT_H, 24, 6, seed, sq);
        if (wy <= gy) {
            base_hit = true;
            base_mat = strata(wx, wy, wz, seed);
            if (wy == gy) top_hit = true;
        }
        if (wy < gy - 1 &&
            value_noise3(wx, wy, wz, 5, seed, SALT_CAVE) >
                160 + (sq * 64) / 1000) {
            carve_hit = true;
        }
        return;
    }

    if (mode == 1 && preset == 0) {             // csg / garden
        const int64_t gy = ground_y(wx, wz, SALT_H, 16, 6, seed, sq);
        if (wy <= gy) {
            base_hit = true;
            base_mat = strata(wx, wy, wz, seed);
            if (wy == gy) top_hit = true;
        }
        const int64_t ix = wx >> 5, iy = wy >> 5, iz = wz >> 5;
        const uint64_t h = hash3(ix, iy, iz, seed, SALT_BLOB);
        if ((h & 255ull) < (uint64_t)(40 + sq / 20)) {
            const int64_t bcx = (ix << 5) + 10 + (int64_t)((h >> 8) & 11ull);
            const int64_t bcy = (iy << 5) + 10 + (int64_t)((h >> 16) & 11ull);
            const int64_t bcz = (iz << 5) + 10 + (int64_t)((h >> 24) & 11ull);
            const int64_t br = 4 + (int64_t)((h >> 32) & 3ull);
            const int64_t dx = wx - bcx;
            const int64_t dy = wy - bcy;
            const int64_t dz = wz - bcz;
            if (dx * dx + dy * dy + dz * dz <= br * br) {
                base_hit = true;
                base_mat = layers::MAT_CHALK;
                const int64_t dy2 = dy + 1;
                if (dx * dx + dy2 * dy2 + dz * dz > br * br)
                    detail_hit = true;
            }
        }
        const uint64_t hc = hash3(ix, iy, iz, seed, SALT_CAVE);
        if ((hc & 255ull) < 32ull) {
            const int64_t ccx = (ix << 5) + 10 + (int64_t)((hc >> 8) & 11ull);
            const int64_t ccy = (iy << 5) + 10 + (int64_t)((hc >> 16) & 11ull);
            const int64_t ccz = (iz << 5) + 10 + (int64_t)((hc >> 24) & 11ull);
            const int64_t cr = 5 + (int64_t)((hc >> 32) & 3ull);
            const int64_t dx = wx - ccx;
            const int64_t dy = wy - ccy;
            const int64_t dz = wz - ccz;
            if (dx * dx + dy * dy + dz * dz <= cr * cr)
                carve_hit = true;
        }
        return;
    }

    // csg / spires
    const int64_t gy = ground_y(wx, wz, SALT_H, 12, 6, seed, sq);
    if (wy <= gy) {
        base_hit = true;
        base_mat = strata(wx, wy, wz, seed);
        if (wy == gy) top_hit = true;
    }
    {
        const int64_t ix = wx >> 6, iz = wz >> 6;
        const uint64_t h = hash3(ix, 0, iz, seed, SALT_COL);
        if ((h & 255ull) < (uint64_t)(64 + sq / 10)) {
            const int64_t ccx = (ix << 6) + 16 + (int64_t)((h >> 8) & 31ull);
            const int64_t ccz = (iz << 6) + 16 + (int64_t)((h >> 16) & 31ull);
            const int64_t cr = 3 + (int64_t)((h >> 24) & 3ull);
            const int64_t cH = 16 + (int64_t)((h >> 32) & 31ull);
            const int64_t dx = wx - ccx;
            const int64_t dz = wz - ccz;
            if (dx * dx + dz * dz <= cr * cr) {
                const int64_t base_y =
                    ground_y(ccx, ccz, SALT_H, 12, 6, seed, sq);
                const int64_t top_y = base_y + cH;
                if (wy <= top_y) {
                    base_hit = true;
                    base_mat = layers::MAT_STONE;
                    if (wy == top_y) top_hit = true;
                }
            }
        }
    }
    {
        const int64_t ix = wx >> 5, iy = wy >> 5, iz = wz >> 5;
        const uint64_t hc = hash3(ix, iy, iz, seed, SALT_CAVE);
        if ((hc & 255ull) < 24ull) {
            const int64_t ccx = (ix << 5) + 10 + (int64_t)((hc >> 8) & 11ull);
            const int64_t ccy = (iy << 5) + 10 + (int64_t)((hc >> 16) & 11ull);
            const int64_t ccz = (iz << 5) + 10 + (int64_t)((hc >> 24) & 11ull);
            const int64_t cr = 4 + (int64_t)((hc >> 32) & 3ull);
            const int64_t dx = wx - ccx;
            const int64_t dy = wy - ccy;
            const int64_t dz = wz - ccz;
            if (dx * dx + dy * dy + dz * dz <= cr * cr)
                carve_hit = true;
        }
    }
}

static inline void emit_voxel(int64_t cx, int64_t cy, int64_t cz,
                              int lx, int ly, int lz, uint64_t base,
                              bool base_hit, uint8_t base_mat, bool top_hit,
                              bool carve_hit, bool detail_hit,
                              uint32_t counts[4]) {
    (void)cx; (void)cy; (void)cz;
    const uint64_t key = base | interleave12((uint32_t)lx, (uint32_t)ly,
                                             (uint32_t)lz);
    if (base_hit) {
        lnh_ins_async(layers::S_BASE, key, base_mat);
        ++counts[0];
    }
    if (top_hit) {
        lnh_ins_async(layers::S_TOP, key, layers::MAT_GRASS);
        ++counts[1];
    }
    if (carve_hit) {
        lnh_ins_async(layers::S_CARVE, key, 1);
        ++counts[2];
    }
    if (detail_hit) {
        lnh_ins_async(layers::S_DETAIL, key, layers::MAT_MOSS);
        ++counts[3];
    }
}

__attribute__((noinline))
static uint32_t emit_chunk(int64_t cx, int64_t cy, int64_t cz,
                           uint64_t seed, uint32_t mode, uint32_t preset,
                           int64_t sq, uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    const int64_t x0 = cx * 16, y0 = cy * 16, z0 = cz * 16;
    const uint64_t base = chunk_base(cx, cy, cz);
    for (int lx = 0; lx < 16; ++lx) {
        const int64_t wx = x0 + lx;
        for (int lz = 0; lz < 16; ++lz) {
            const int64_t wz = z0 + lz;
            for (int ly = 0; ly < 16; ++ly) {
                const int64_t wy = y0 + ly;
                bool base_hit, top_hit, carve_hit, detail_hit;
                uint8_t base_mat;
                eval_voxel(wx, wy, wz, seed, mode, preset, sq,
                           base_hit, base_mat, top_hit, carve_hit, detail_hit);
                emit_voxel(cx, cy, cz, lx, ly, lz, base,
                           base_hit, base_mat, top_hit, carve_hit, detail_hit,
                           counts);
            }
        }
    }
    lnh_sync();
    return counts[0] + counts[1] + counts[2] + counts[3];
}

// --- ordered chunk extraction ---------------------------------------------
static uint32_t extract_chunk(uint64_t str, int64_t cx, int64_t cy, int64_t cz,
                              uint8_t *out) {
    memset(out, 0, layers::NV);
    uint32_t found = 0;
    const uint64_t base = chunk_base(cx, cy, cz);
    const uint64_t limit = base + 0x1000ull;
    if (!lnh_get_first(str)) return 0;
    for (;;) {
        const uint128_t k = lnh_core.result.key;
        if (k >= (uint128_t)base && k < (uint128_t)limit) {
            const uint32_t idx = (uint32_t)((uint64_t)k & 0xFFFull);
            uint32_t lx = 0, ly = 0, lz = 0;
            for (int i = 0; i < 4; ++i) {
                lx |= ((idx >> (3 * i)) & 1u) << i;
                ly |= ((idx >> (3 * i + 1)) & 1u) << i;
                lz |= ((idx >> (3 * i + 2)) & 1u) << i;
            }
            out[(lx << 8) | (ly << 4) | lz] =
                (uint8_t)(lnh_core.result.value & 0xFF);
            ++found;
        }
        if (!lnh_next(str, k)) break;
    }
    return found;
}

}  // namespace morton

#endif
