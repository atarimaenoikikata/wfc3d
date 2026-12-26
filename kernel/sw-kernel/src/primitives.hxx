#ifndef WFC3D_PRIMITIVES_HXX_
#define WFC3D_PRIMITIVES_HXX_

#include "layers.hxx"

namespace layers {

// --- synthetic primitives (no WFC, no canopy) -----------------------------
// A deliberately tiny integer-only source for the "LNH-only" ablation mode.
// The kernel emits four sparse layers (BASE/TOP/CARVE/DETAIL) from a CSG
// preset; the host never uploads voxels in this mode.  The presets are
// independent of the WFC tileset preset and use periodic integer geometry
// (period 48 in x/z) so adjacent chunks seam together and every chunk is
// deterministic.  Presets:
//   0 garden   rooted blobs, moss caps, tunnels and floating rocks (classic)
//   1 spires   rolling ground, four tapered towers, a stone ring and debris
//   2 caverns  deep strata, winding tunnels, chambers, rock pillars, debris
//   3 crystals chalk crystal clusters, rolling ground, moss caps and debris

static const uint32_t CSG_GARDEN   = 0;
static const uint32_t CSG_SPIRES   = 1;
static const uint32_t CSG_CAVERNS  = 2;
static const uint32_t CSG_CRYSTALS = 3;
static const uint32_t CSG_PRESET_COUNT = 4;

static inline int32_t wrap48(int64_t d) {
    int32_t m = (int32_t)(d % 48);
    if (m < 0) m += 48;
    if (m > 24) m -= 48;
    return m;
}

static inline int32_t iabs32(int32_t v) { return v < 0 ? -v : v; }

// Periodic rolling hills in [0, 7], used by the spires/caverns/crystals
// presets to avoid a flat slab.
static inline int32_t hill48(int64_t wx, int64_t wz) {
    const int32_t ax = iabs32(wrap48(wx));
    const int32_t az = iabs32(wrap48(wz));
    return (24 - ax) / 6 + (24 - az) / 8;
}

struct Blob { int32_t x, y, z, r; };
struct Tower { int32_t x, z, h, r; };
struct Crystal { int32_t x, z, r; };

static const Blob kBlobs[4] = {
    { 10, 12, 10, 8 },
    { 34, 16, 22, 9 },
    { 20, 22, 40, 8 },
    { 46, 14, 28, 7 },
};

// Moss caps sit on the blob tops so they stay connected to the ground.
static const Blob kDetail[4] = {
    { 10, 20, 10, 2 },
    { 34, 25, 22, 2 },
    { 20, 30, 40, 2 },
    { 46, 21, 28, 2 },
};

// Small detached rocks (interior to a chunk): LNH BFS pruning removes them
// when enabled, while the connected blobs/trunks survive.
static const Blob kDebris[4] = {
    { 6, 27, 6, 2 },
    { 38, 28, 12, 2 },
    { 28, 27, 44, 2 },
    { 4, 28, 36, 2 },
};

static const Tower kSpires[4] = {
    { 8, 24, 58, 6 },
    { 40, 24, 48, 5 },
    { 24, 8, 68, 7 },
    { 24, 40, 54, 6 },
};

static const Blob kSpireDebris[4] = {
    { 23, 40, 23, 2 },
    { 40, 39, 39, 2 },
    { 8, 56, 39, 2 },
    { 39, 40, 8, 2 },
};

static const Tower kCavePillars[4] = {
    { 10, 10, 34, 4 },
    { 36, 14, 42, 5 },
    { 22, 38, 30, 4 },
    { 44, 32, 38, 4 },
};

static const Blob kCaveChambers[4] = {
    { 10, -8, 10, 7 },
    { 38, -12, 22, 8 },
    { 22, -14, 40, 7 },
    { 44, -4, 36, 6 },
};

static const Blob kCaveDebris[4] = {
    { 6, 28, 6, 2 },
    { 39, 24, 23, 2 },
    { 23, 36, 39, 2 },
    { 40, 36, 8, 2 },
};

static const Crystal kCrystals[7] = {
    { 10, 10, 18 },
    { 34, 14, 22 },
    { 20, 38, 20 },
    { 42, 34, 16 },
    { 24, 24, 14 },
    { 2, 2, 10 },
    { 44, 44, 9 },
};

static const Blob kCrystalDebris[4] = {
    { 23, 40, 23, 2 },
    { 39, 38, 39, 2 },
    { 8, 44, 39, 2 },
    { 40, 36, 8, 2 },
};

// Shared tapered-tower test (used by spires and caverns).
static inline bool tower_hit(const Tower& t, int64_t wx, int64_t wy,
                             int64_t wz, bool& top_hit) {
    if (wy < -1 || wy > t.h) return false;
    const int64_t dx = wrap48(wx - t.x);
    const int64_t dz = wrap48(wz - t.z);
    const int64_t y = wy < 0 ? 0 : wy;
    int32_t r = t.r - (int32_t)((y * (t.r - 2)) / t.h);
    if (r < 1) r = 1;
    if (dx * dx + dz * dz > (int64_t)r * r) return false;
    if (wy >= t.h - 1) top_hit = true;
    return true;
}

static inline bool sphere_hit(const Blob& b, int64_t wx, int64_t wy,
                              int64_t wz) {
    const int64_t dx = wrap48(wx - b.x);
    const int64_t dy = wy - b.y;
    const int64_t dz = wrap48(wz - b.z);
    return dx * dx + dy * dy + dz * dz <= (int64_t)b.r * b.r;
}

static inline void eval_garden(int64_t wx, int64_t wy, int64_t wz,
                               bool& base_hit, bool& top_hit,
                               bool& carve_hit, bool& detail_hit,
                               uint8_t& base_mat) {
    base_mat = MAT_STONE;
    // Thin ground slab y in [0, 3).
    base_hit = (wy >= 0 && wy < 3);
    top_hit = (wy == 2);

    // Solid blobs; top-facing shell gets grass.  A short root column
    // connects each blob to the ground so the main shapes form one
    // reachable component.
    for (int b = 0; b < 4; ++b) {
        const Blob& bl = kBlobs[b];
        const int64_t dx = wrap48(wx - bl.x);
        const int64_t dy = wy - bl.y;
        const int64_t dz = wrap48(wz - bl.z);
        const int64_t r = bl.r;
        const int64_t d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= r * r) {
            base_hit = true;
            if (d2 > (r - 1) * (r - 1) && dy > 0 &&
                3 * dy * dy > dx * dx + dz * dz)
                top_hit = true;
        }
        if (wy >= 0 && wy <= bl.y && dx * dx + dz * dz <= 4)
            base_hit = true;
    }

    for (int b = 0; b < 4; ++b) {
        if (sphere_hit(kDebris[b], wx, wy, wz)) base_hit = true;
    }

    // Crossing tunnels through the ground and a shaft.
    {
        const int64_t dy = wy - 1;
        const int64_t dz = wrap48(wz - 10);
        if (dy * dy + dz * dz <= 4) carve_hit = true;
    }
    {
        const int64_t dy = wy - 1;
        const int64_t dx = wrap48(wx - 14);
        if (dy * dy + dx * dx <= 4) carve_hit = true;
    }
    {
        const int64_t dx = wrap48(wx - 24);
        const int64_t dz = wrap48(wz - 24);
        if (dx * dx + dz * dz <= 9 && wy >= 0 && wy < 24)
            carve_hit = true;
    }

    for (int b = 0; b < 4; ++b) {
        if (sphere_hit(kDetail[b], wx, wy, wz)) {
            detail_hit = true;
            break;
        }
    }
}

static inline void eval_spires(int64_t wx, int64_t wy, int64_t wz,
                               bool& base_hit, bool& top_hit,
                               bool& carve_hit, bool& detail_hit,
                               uint8_t& base_mat) {
    base_mat = MAT_STONE;
    // Rolling ground slab from y=-8 to a hill top in 1..8.
    const int32_t gh = 1 + hill48(wx + 7, wz - 5);
    if (wy >= -8 && wy <= gh) {
        base_hit = true;
        if (wy == gh) top_hit = true;
    }

    // Four tapered towers around a stone ring (ring radius 16, y 20..24).
    for (int b = 0; b < 4; ++b) {
        const Tower& t = kSpires[b];
        if (tower_hit(t, wx, wy, wz, top_hit)) base_hit = true;
        const int64_t dx = wrap48(wx - t.x);
        const int64_t dy = wy - t.h;
        const int64_t dz = wrap48(wz - t.z);
        if (dx * dx + dy * dy + dz * dz <= 4) detail_hit = true;
    }
    {
        const int64_t dx = wrap48(wx - 24);
        const int64_t dz = wrap48(wz - 24);
        const int64_t d2 = dx * dx + dz * dz;
        if (wy >= 20 && wy <= 24 && d2 >= 225 && d2 <= 289) {
            base_hit = true;
            if (wy == 24) top_hit = true;
        }
    }
    for (int b = 0; b < 4; ++b) {
        if (sphere_hit(kSpireDebris[b], wx, wy, wz)) base_hit = true;
    }
}

static inline void eval_caverns(int64_t wx, int64_t wy, int64_t wz,
                                bool& base_hit, bool& top_hit,
                                bool& carve_hit, bool& detail_hit,
                                uint8_t& base_mat) {
    base_mat = MAT_STONE;
    // Thick strata: y from -24 to a rolling surface in 6..13.
    const int32_t gh = 6 + hill48(wx - 10, wz + 14);
    if (wy >= -24 && wy <= gh) {
        base_hit = true;
        if (wy == gh) top_hit = true;
    }

    // Natural rock pillars rising out of the ground.
    for (int b = 0; b < 4; ++b) {
        const Tower& t = kCavePillars[b];
        if (tower_hit(t, wx, wy, wz, top_hit)) base_hit = true;
        const int64_t dx = wrap48(wx - t.x);
        const int64_t dy = wy - t.h;
        const int64_t dz = wrap48(wz - t.z);
        if (dx * dx + dy * dy + dz * dz <= 4) detail_hit = true;
    }

    // Winding horizontal tunnel along x at y=2.
    {
        const int32_t path_z = 10 + (int32_t)((wrap48(wx) * 6) / 24);
        const int64_t dy = wy - 2;
        const int64_t dz = wrap48(wz - path_z);
        if (dy * dy + dz * dz <= 9) carve_hit = true;
    }
    // Winding horizontal tunnel along z at y=-6.
    {
        const int32_t path_x = 30 + (int32_t)((wrap48(wz) * 6) / 24);
        const int64_t dy = wy + 6;
        const int64_t dx = wrap48(wx - path_x);
        if (dx * dx + dy * dy <= 9) carve_hit = true;
    }
    // Vertical shaft opening the caves to the surface.
    {
        const int64_t dx = wrap48(wx - 24);
        const int64_t dz = wrap48(wz - 24);
        if (dx * dx + dz * dz <= 9 && wy >= -24 && wy <= gh)
            carve_hit = true;
    }
    // Underground chambers.
    for (int b = 0; b < 4; ++b) {
        if (sphere_hit(kCaveChambers[b], wx, wy, wz)) carve_hit = true;
    }
    // Detached debris rocks above the surface.
    for (int b = 0; b < 4; ++b) {
        if (sphere_hit(kCaveDebris[b], wx, wy, wz)) base_hit = true;
    }
}

static inline void eval_crystals(int64_t wx, int64_t wy, int64_t wz,
                                 bool& base_hit, bool& top_hit,
                                 bool& carve_hit, bool& detail_hit,
                                 uint8_t& base_mat) {
    base_mat = MAT_STONE;
    // Low rolling ground slab from y=-6 to a surface in 2..9.
    const int32_t gh = 2 + hill48(wx + 12, wz - 8);
    if (wy >= -6 && wy <= gh) {
        base_hit = true;
        if (wy == gh) top_hit = true;
    }
    // Tall chalk diamonds rooted at y=1: 3*(|dx|+|dz|) + |dy| <= r.
    for (int b = 0; b < 7; ++b) {
        const Crystal& c = kCrystals[b];
        const int64_t dx = wrap48(wx - c.x);
        const int64_t dz = wrap48(wz - c.z);
        const int64_t cy = (int64_t)c.r + 1;
        const int64_t dy = wy - cy;
        const int64_t dist = 3 * (iabs32((int32_t)dx) + iabs32((int32_t)dz)) +
                             iabs32((int32_t)dy);
        if (dist <= c.r) {
            base_hit = true;
            base_mat = MAT_CHALK;
        }
        // Moss cap at the crystal tip.
        const int64_t ty = wy - (2 * (int64_t)c.r + 1);
        if (dx * dx + ty * ty + dz * dz <= 4) detail_hit = true;
    }
    // Small floating crystal shards (diamond-shaped debris).
    for (int b = 0; b < 4; ++b) {
        const Blob& bl = kCrystalDebris[b];
        const int64_t dx = wrap48(wx - bl.x);
        const int64_t dy = wy - bl.y;
        const int64_t dz = wrap48(wz - bl.z);
        const int64_t dist = iabs32((int32_t)dx) + iabs32((int32_t)dy) +
                             iabs32((int32_t)dz);
        if (dist <= bl.r) {
            base_hit = true;
            base_mat = MAT_CHALK;
        }
    }
}

static uint32_t emit_primitives_chunk(int64_t cx, int64_t cy, int64_t cz,
                                      uint32_t preset, uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    if (preset >= CSG_PRESET_COUNT) preset = CSG_GARDEN;
    for (int lx = 0; lx < 16; ++lx) {
        const int64_t wx = cx * 16 + lx;
        for (int ly = 0; ly < 16; ++ly) {
            const int64_t wy = cy * 16 + ly;
            for (int lz = 0; lz < 16; ++lz) {
                const int64_t wz = cz * 16 + lz;
                bool base_hit = false, top_hit = false;
                bool carve_hit = false, detail_hit = false;
                uint8_t base_mat = MAT_STONE;
                switch (preset) {
                    case CSG_SPIRES:
                        eval_spires(wx, wy, wz, base_hit, top_hit,
                                    carve_hit, detail_hit, base_mat);
                        break;
                    case CSG_CAVERNS:
                        eval_caverns(wx, wy, wz, base_hit, top_hit,
                                     carve_hit, detail_hit, base_mat);
                        break;
                    case CSG_CRYSTALS:
                        eval_crystals(wx, wy, wz, base_hit, top_hit,
                                      carve_hit, detail_hit, base_mat);
                        break;
                    default:
                        eval_garden(wx, wy, wz, base_hit, top_hit,
                                    carve_hit, detail_hit, base_mat);
                        break;
                }

                const uint128_t key = voxel_key(cx, cy, cz, lx, ly, lz);
                if (base_hit) {
                    lnh_ins_async(S_BASE, key, base_mat);
                    ++counts[0];
                }
                if (top_hit) {
                    lnh_ins_async(S_TOP, key, MAT_GRASS);
                    ++counts[1];
                }
                if (carve_hit) {
                    // Presence is encoded by the key; the value is non-zero so
                    // host extraction can see the mask as a material array.
                    lnh_ins_async(S_CARVE, key, 1);
                    ++counts[2];
                }
                if (detail_hit) {
                    lnh_ins_async(S_DETAIL, key, MAT_MOSS);
                    ++counts[3];
                }
            }
        }
    }
    lnh_sync();
    return counts[0] + counts[1] + counts[2] + counts[3];
}

}  // namespace layers

#endif
