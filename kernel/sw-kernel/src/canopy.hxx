#ifndef WFC3D_CANOPY_HXX_
#define WFC3D_CANOPY_HXX_

#include <stdint.h>

// Deterministic 3D sweeping branch/vine canopy generator (integer-only, no FPU).
// Produces a 16x16x16 chunk overlay packed at 2 bits per voxel (128 uint64 words):
//   0 = empty (keep WFC voxel)
//   1 = bark / dark vine
//   2 = moss
//
// Coordinates are world voxel coordinates with horizontal period 96, so arches
// and trunks cross chunk seams seamlessly across an infinite world.
namespace canopy {

static const int32_t PERIOD = 96;
static const int32_t CHUNK_VOX = 16;
static const int32_t MASK_WORDS = 128;   // 4096 voxels * 2 bits / 64

// 64-entry sine LUT covering [0, 2*pi), scaled by 1024.
static inline int32_t sin64(int32_t idx) {
    static const int16_t lut[64] = {
           0,   100,   200,   297,   392,   483,   569,   650,
         724,   792,   851,   903,   946,   980,  1004,  1019,
        1024,  1019,  1004,   980,   946,   903,   851,   792,
         724,   650,   569,   483,   392,   297,   200,   100,
           0,  -100,  -200,  -297,  -392,  -483,  -569,  -650,
        -724,  -792,  -851,  -903,  -946,  -980, -1004, -1019,
       -1024, -1019, -1004,  -980,  -946,  -903,  -851,  -792,
        -724,  -650,  -569,  -483,  -392,  -297,  -200,  -100
    };
    return (int32_t)lut[idx & 63];
}

// Sine with 256-step period [0, 256) -> [-1024, 1024], linear interpolation.
static inline int32_t sin256(int32_t p) {
    const int32_t pm = p & 255;
    const int32_t i = pm >> 2;
    const int32_t f = pm & 3;
    const int32_t a = sin64(i);
    const int32_t b = sin64(i + 1);
    return a + (((b - a) * f) >> 2);
}

static inline int32_t cos256(int32_t p) {
    return sin256(p + 64);
}

// Wrap signed coordinate difference into [-PERIOD/2, PERIOD/2).
static inline int32_t wrap_p(int32_t d) {
    const int32_t half = PERIOD / 2;
    int32_t m = (d + half) % PERIOD;
    if (m < 0) m += PERIOD;
    return m - half;
}

// Map world coordinate * k into 256-step phase for PERIOD = 96.
// Use integer floor-mod so negative coordinates wrap identically in C and Python.
static inline int32_t phase_p(int32_t coord, int32_t k, int32_t ph_off) {
    return ((coord * k * 256) / PERIOD + ph_off) & 255;
}

struct Arch {
    int16_t c0, y0;
    int16_t ac, ay;
    int16_t k;
    int16_t ph;      // 0..255
    int16_t rad_q4;  // radius * 16
    int16_t y_ph;    // y phase offset (0..255)
    int16_t r_ph;    // radius modulation phase
    int16_t r_mod;   // modulation amplitude (out of 1024)
};

struct Trunk {
    int16_t tx, tz;
    int16_t y_min, y_max;
    int16_t rad_q4;
    int16_t amp_q4;
    int16_t ph;      // 0..255
};

static inline void compute_chunk(int64_t cx, int64_t cy, int64_t cz,
                                 uint64_t seed, uint64_t out[MASK_WORDS]) {
    // 5 sweeping arches along X (z, y oscillate with x).
    static const Arch arches_x[5] = {
        { 16, 18, 18, 14, 1,   8, 45, 20, 29, 225 },
        { 52, 24, 20, 15, 1,  86, 40, 20, 29, 225 },
        { 82, 15, 16, 12, 1, 163, 35, 20, 29, 225 },
        { 34, 28, 15, 11, 2,  45, 30, 20, 29, 200 },
        { 68, 20, 14, 13, 2, 134, 29, 20, 29, 200 },
    };
    // 5 sweeping arches along Z (x, y oscillate with z).
    static const Arch arches_z[5] = {
        { 18, 20, 16, 15, 1,  33, 46, 16, 49, 205 },
        { 54, 26, 19, 14, 1, 110, 40, 16, 49, 205 },
        { 80, 14, 14, 12, 1, 200, 34, 16, 49, 205 },
        { 36, 22, 17, 12, 2,  65, 30, 16, 49, 190 },
        { 70, 30, 12, 10, 2, 155, 27, 16, 49, 190 },
    };
    // 4 twisting vertical trunks anchoring the arches to the plateaus.
    static const Trunk trunks[4] = {
        { 18, 16, -12, 34, 42, 48,   0 },
        { 54, 52, -12, 42, 48, 61,  73 },
        { 82, 28, -12, 36, 38, 45, 126 },
        { 32, 74, -12, 38, 42, 51, 183 },
    };

    // Deterministic phase offset from seed (0..255).
    const int32_t ph0 = (int32_t)((seed * 2654435761ull) >> 24) & 255;

    for (int i = 0; i < MASK_WORDS; ++i) out[i] = 0;

    // Precompute per-x arch centres and radii for arches_x (stack: ~200 bytes).
    int32_t ax_zc[5][CHUNK_VOX];
    int32_t ax_yc[5][CHUNK_VOX];
    int32_t ax_r2[5][CHUNK_VOX];
    for (int a = 0; a < 5; ++a) {
        const Arch& ar = arches_x[a];
        for (int lx = 0; lx < CHUNK_VOX; ++lx) {
            const int32_t wx = (int32_t)(cx * CHUNK_VOX + lx);
            const int32_t ang = phase_p(wx, ar.k, ar.ph + ph0);
            ax_zc[a][lx] = ar.c0 + ((ar.ac * sin256(ang)) >> 10);
            ax_yc[a][lx] = ar.y0 + ((ar.ay * sin256(ang + ar.y_ph)) >> 10);
            const int32_t rq4 = (ar.rad_q4 * (1024 + ((ar.r_mod * sin256(ang * 3 + ar.r_ph)) >> 10))) >> 10;
            ax_r2[a][lx] = (rq4 * rq4) >> 8;  // voxel^2 scaled by 1 (since (q4)^2 / 256)
        }
    }

    // Precompute per-z arch centres and radii for arches_z.
    int32_t az_xc[5][CHUNK_VOX];
    int32_t az_yc[5][CHUNK_VOX];
    int32_t az_r2[5][CHUNK_VOX];
    for (int a = 0; a < 5; ++a) {
        const Arch& ar = arches_z[a];
        for (int lz = 0; lz < CHUNK_VOX; ++lz) {
            const int32_t wz = (int32_t)(cz * CHUNK_VOX + lz);
            const int32_t ang = phase_p(wz, ar.k, ar.ph + ph0);
            az_xc[a][lz] = ar.c0 + ((ar.ac * sin256(ang)) >> 10);
            az_yc[a][lz] = ar.y0 + ((ar.ay * sin256(ang + ar.y_ph)) >> 10);
            const int32_t rq4 = (ar.rad_q4 * (1024 + ((ar.r_mod * sin256(ang * 3 + ar.r_ph)) >> 10))) >> 10;
            az_r2[a][lz] = (rq4 * rq4) >> 8;
        }
    }

    // Precompute per-y trunk centres and radii.
    int32_t tr_xc[4][CHUNK_VOX];
    int32_t tr_zc[4][CHUNK_VOX];
    int32_t tr_r2[4][CHUNK_VOX];
    for (int t = 0; t < 4; ++t) {
        const Trunk& tr = trunks[t];
        for (int ly = 0; ly < CHUNK_VOX; ++ly) {
            const int32_t wy = (int32_t)(cy * CHUNK_VOX + ly);
            const int32_t pyx = ((wy * 256) / 52 + tr.ph + ph0) & 255;
            const int32_t pyz = ((wy * 256) / 60 + tr.ph + ph0) & 255;
            tr_xc[t][ly] = tr.tx + ((tr.amp_q4 * sin256(pyx)) >> 14);
            tr_zc[t][ly] = tr.tz + ((tr.amp_q4 * cos256(pyz)) >> 14);
            // Flare slightly near the base (wy < 6).
            int32_t flare = 1024;
            if (wy < 6) {
                int32_t d = 6 - wy;
                if (d > 10) d = 10;
                flare = 1024 + d * 36;
            }
            const int32_t rq4 = (tr.rad_q4 * flare) >> 10;
            tr_r2[t][ly] = (rq4 * rq4) >> 8;
        }
    }

    for (int lx = 0; lx < CHUNK_VOX; ++lx) {
        const int32_t wx = (int32_t)(cx * CHUNK_VOX + lx);
        for (int ly = 0; ly < CHUNK_VOX; ++ly) {
            const int32_t wy = (int32_t)(cy * CHUNK_VOX + ly);
            for (int lz = 0; lz < CHUNK_VOX; ++lz) {
                const int32_t wz = (int32_t)(cz * CHUNK_VOX + lz);
                bool hit = false;

                for (int a = 0; a < 5 && !hit; ++a) {
                    const int32_t dz = wrap_p(wz - ax_zc[a][lx]);
                    const int32_t dy = wy - ax_yc[a][lx];
                    if (dz * dz + dy * dy <= ax_r2[a][lx]) hit = true;
                }
                for (int a = 0; a < 5 && !hit; ++a) {
                    const int32_t dx = wrap_p(wx - az_xc[a][lz]);
                    const int32_t dy = wy - az_yc[a][lz];
                    if (dx * dx + dy * dy <= az_r2[a][lz]) hit = true;
                }
                for (int t = 0; t < 4 && !hit; ++t) {
                    if (wy > trunks[t].y_min && wy < trunks[t].y_max) {
                        const int32_t dx = wrap_p(wx - tr_xc[t][ly]);
                        const int32_t dz = wrap_p(wz - tr_zc[t][ly]);
                        if (dx * dx + dz * dz <= tr_r2[t][ly]) hit = true;
                    }
                }

                if (hit) {
                    // Deterministic moss mottling on vines/trunks.
                    const int32_t h = sin256(wx * 22 + wy * 30 + wz * 38 + ph0);
                    const uint64_t code = (h > 460) ? 2ull : 1ull;  // 2=moss, 1=bark
                    const int idx = (lx * 256) + (ly * 16) + lz;
                    out[idx >> 5] |= code << ((idx & 31) * 2);
                }
            }
        }
    }
}

}  // namespace canopy

#endif
