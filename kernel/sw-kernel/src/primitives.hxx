#ifndef WFC3D_PRIMITIVES_HXX_
#define WFC3D_PRIMITIVES_HXX_

#include "layers.hxx"

namespace layers {

// --- synthetic primitives (no WFC, no canopy) -----------------------------
// A deliberately tiny integer-only source for the "LNH-only" ablation mode.
// The kernel emits four sparse layers (BASE/TOP/CARVE/DETAIL) from a CSG
// preset; the host never uploads voxels in this mode.  The presets are
// independent of the WFC tileset preset.  Garden is seeded and hashed per
// 48x48 macro-cell (non-periodic, seam-consistent); the other presets still
// use the fixed periodic integer geometry (period 48 in x/z).  Presets:
//   0 garden   seeded rooted blobs, moss caps, tunnels and floating rocks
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

// --- seeded hashed macro-cell garden geometry ------------------------------
// The garden preset (the default CSG preset) is a pure deterministic function
// of (seed, cx, cy, cz): no sequential RNG state, no periodic wrap.  Features
// are generated per 48x48 macro-cell in the y-cell [0, 47] from a hash of
// (seed, cell x, cell z, salt), then culled against the chunk's bounding box.
// A feature crossing a chunk face is generated identically by both chunks, so
// independently streamed chunks seam together.  All math is integer-only and
// the per-chunk feature lists live in a small stack struct.

static inline uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint64_t hash_cell(uint64_t seed, int64_t a, int64_t b,
                                 int64_t c, uint64_t salt) {
    uint64_t h = seed ^ (salt * 0x9E3779B97F4A7C15ull);
    h ^= (uint64_t)a * 0xBF58476D1CE4E5B9ull;
    h = mix64(h);
    h ^= (uint64_t)b * 0x94D049BB133111EBull;
    h = mix64(h);
    h ^= (uint64_t)c * 0xD6E8FEB86659FD93ull;
    return mix64(h);
}

static inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    const int64_t r = a % b;
    if (r < 0) --q;
    return q;
}

static const int32_t GARDEN_CELL = 48;
static const int32_t GARDEN_MARGIN = 8;
static const uint64_t SALT_GARDEN_BLOB      = 0x1001ull;
static const uint64_t SALT_GARDEN_EXTRA     = 0x2002ull;
static const uint64_t SALT_GARDEN_DEBRIS    = 0x3003ull;
static const uint64_t SALT_GARDEN_TUNNEL_X  = 0x4004ull;
static const uint64_t SALT_GARDEN_TUNNEL_Z  = 0x5005ull;
static const uint64_t SALT_GARDEN_SHAFT     = 0x6006ull;
static const uint64_t SALT_GARDEN_GROUND    = 0x7007ull;

static const int32_t GARDEN_MAX_BLOBS  = 24;
static const int32_t GARDEN_MAX_CAPS   = 24;
static const int32_t GARDEN_MAX_DEBRIS = 20;
static const int32_t GARDEN_MAX_CARVES = 16;

struct GardenBlob { int32_t x, y, z, r, root_r; };
struct GardenCap { int32_t x, y, z, r; };
struct GardenDebris { int32_t x, y, z, r; };
// axis 0: tunnel along x in [a0, a1], centred at y=b, z=c
// axis 1: tunnel along z in [a0, a1], centred at y=b, x=c
// axis 2: vertical shaft at x=a0, z=a1, y in [0, b]
struct GardenCarve { int32_t axis, a0, a1, b, c, r2; };

struct GardenChunk {
    int32_t nb, nc, nd, nv;
    GardenBlob blobs[GARDEN_MAX_BLOBS];
    GardenCap caps[GARDEN_MAX_CAPS];
    GardenDebris debris[GARDEN_MAX_DEBRIS];
    GardenCarve carves[GARDEN_MAX_CARVES];
};

static inline bool garden_overlaps(int32_t minx, int32_t maxx,
                                   int32_t miny, int32_t maxy,
                                   int32_t minz, int32_t maxz,
                                   int64_t x0, int64_t x1,
                                   int64_t y0, int64_t y1,
                                   int64_t z0, int64_t z1) {
    return (int64_t)maxx >= x0 && (int64_t)minx <= x1 &&
           (int64_t)maxy >= y0 && (int64_t)miny <= y1 &&
           (int64_t)maxz >= z0 && (int64_t)minz <= z1;
}

// Seeded integer value noise: smooth ground surface in y = 1..4.
static inline int32_t garden_ground_height(int64_t wx, int64_t wz,
                                           uint64_t seed) {
    const int32_t G = 24;
    const int64_t ix = floor_div(wx, G);
    const int64_t iz = floor_div(wz, G);
    const int32_t u = (int32_t)(wx - ix * G);
    const int32_t v = (int32_t)(wz - iz * G);
    const int32_t h00 = (int32_t)(hash_cell(seed, ix, 0, iz,
                                            SALT_GARDEN_GROUND) & 3);
    const int32_t h10 = (int32_t)(hash_cell(seed, ix + 1, 0, iz,
                                            SALT_GARDEN_GROUND) & 3);
    const int32_t h01 = (int32_t)(hash_cell(seed, ix, 0, iz + 1,
                                            SALT_GARDEN_GROUND) & 3);
    const int32_t h11 = (int32_t)(hash_cell(seed, ix + 1, 0, iz + 1,
                                            SALT_GARDEN_GROUND) & 3);
    const int32_t top = h00 * (G - u) * (G - v) +
                        h10 * u * (G - v) +
                        h01 * (G - u) * v +
                        h11 * u * v;
    return 1 + top / (G * G);
}

static inline void garden_add_blob(GardenChunk& gc, int32_t bx, int32_t by,
                                   int32_t bz, int32_t br, int32_t root_r,
                                   int32_t cdx, int32_t cdz, int32_t cr,
                                   int64_t x0, int64_t x1, int64_t y0,
                                   int64_t y1, int64_t z0, int64_t z1) {
    const int32_t bbox_r = br > root_r ? br : root_r;
    if (garden_overlaps(bx - bbox_r, bx + bbox_r, 0, by + br,
                        bz - bbox_r, bz + bbox_r, x0, x1, y0, y1, z0, z1)) {
        if (gc.nb < GARDEN_MAX_BLOBS) {
            GardenBlob& b = gc.blobs[gc.nb++];
            b.x = bx; b.y = by; b.z = bz; b.r = br; b.root_r = root_r;
        }
    }
    const int32_t cx = bx + cdx;
    const int32_t cy = by + br;
    const int32_t cz = bz + cdz;
    if (garden_overlaps(cx - cr, cx + cr, cy - cr, cy + cr,
                        cz - cr, cz + cr, x0, x1, y0, y1, z0, z1)) {
        if (gc.nc < GARDEN_MAX_CAPS) {
            GardenCap& c = gc.caps[gc.nc++];
            c.x = cx; c.y = cy; c.z = cz; c.r = cr;
        }
    }
}

static inline void garden_add_carve(GardenChunk& gc, int32_t axis,
                                    int32_t a0, int32_t a1, int32_t b,
                                    int32_t c, int32_t tr,
                                    int64_t x0, int64_t x1, int64_t y0,
                                    int64_t y1, int64_t z0, int64_t z1) {
    bool hit;
    if (axis == 0) {
        hit = garden_overlaps(a0, a1, b - tr, b + tr, c - tr, c + tr,
                              x0, x1, y0, y1, z0, z1);
    } else if (axis == 1) {
        hit = garden_overlaps(c - tr, c + tr, b - tr, b + tr, a0, a1,
                              x0, x1, y0, y1, z0, z1);
    } else {
        hit = garden_overlaps(a0 - tr, a0 + tr, 0, b, a1 - tr, a1 + tr,
                              x0, x1, y0, y1, z0, z1);
    }
    if (hit && gc.nv < GARDEN_MAX_CARVES) {
        GardenCarve& v = gc.carves[gc.nv++];
        v.axis = axis; v.a0 = a0; v.a1 = a1; v.b = b; v.c = c; v.r2 = tr * tr;
    }
}

static inline void garden_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                      int64_t x0, int64_t x1, int64_t y0,
                                      int64_t y1, int64_t z0, int64_t z1,
                                      GardenChunk& gc) {
    const int32_t cellx = (int32_t)(ix * GARDEN_CELL);
    const int32_t cellz = (int32_t)(iz * GARDEN_CELL);

    // Four regular jittered blobs in 2x2 sub-cells of 24x24.
    for (int slot = 0; slot < 4; ++slot) {
        const uint64_t h = hash_cell(seed, ix, 0, iz,
                                     SALT_GARDEN_BLOB + (uint64_t)slot);
        const int32_t sx = slot & 1;
        const int32_t sz = (slot >> 1) & 1;
        const int32_t bx = cellx + sx * 24 + 12 +
                           ((int32_t)(h & 15) - 8);
        const int32_t bz = cellz + sz * 24 + 12 +
                           ((int32_t)((h >> 8) & 15) - 8);
        const int32_t by = 10 + (int32_t)((h >> 16) % 11);
        const int32_t br = 6 + (int32_t)((h >> 24) & 3);
        const int32_t root_r = 1 + (int32_t)((h >> 26) & 1);
        const int32_t cdx = (int32_t)((h >> 27) % 3) - 1;
        const int32_t cdz = (int32_t)((h >> 29) % 3) - 1;
        const int32_t cr = 1 + (int32_t)((h >> 31) & 1);
        garden_add_blob(gc, bx, by, bz, br, root_r, cdx, cdz, cr,
                        x0, x1, y0, y1, z0, z1);
    }

    // Optional fifth smaller blob: varies the per-cell blob count (4 or 5).
    {
        const uint64_t h = hash_cell(seed, ix, 0, iz, SALT_GARDEN_EXTRA);
        if ((h & 1) == 0) {
            const int32_t bx = cellx + 4 + (int32_t)((h >> 8) % 40);
            const int32_t bz = cellz + 4 + (int32_t)((h >> 20) % 40);
            const int32_t by = 11 + (int32_t)((h >> 32) % 9);
            const int32_t br = 4 + (int32_t)((h >> 40) & 3);
            const int32_t root_r = 1;
            const int32_t cdx = (int32_t)((h >> 44) % 3) - 1;
            const int32_t cdz = (int32_t)((h >> 46) % 3) - 1;
            const int32_t cr = 1 + (int32_t)((h >> 48) & 1);
            garden_add_blob(gc, bx, by, bz, br, root_r, cdx, cdz, cr,
                            x0, x1, y0, y1, z0, z1);
        }
    }

    // Floating debris: 3 guaranteed pieces per cell (50% chance of a 4th),
    // placed above every blob/cap so BFS pruning removes them as detached.
    for (int d = 0; d < 4; ++d) {
        const uint64_t h = hash_cell(seed, ix, 0, iz,
                                     SALT_GARDEN_DEBRIS + (uint64_t)d);
        if (d == 3 && (h & 1) != 0) continue;
        const int32_t bx = cellx + 4 + (int32_t)((h >> 0) % 40);
        const int32_t bz = cellz + 4 + (int32_t)((h >> 12) % 40);
        const int32_t by = 36 + (int32_t)((h >> 24) % 7);
        const int32_t br = 1 + (int32_t)((h >> 36) & 1);
        if (garden_overlaps(bx - br, bx + br, by - br, by + br,
                            bz - br, bz + br, x0, x1, y0, y1, z0, z1)) {
            if (gc.nd < GARDEN_MAX_DEBRIS) {
                GardenDebris& d_ = gc.debris[gc.nd++];
                d_.x = bx; d_.y = by; d_.z = bz; d_.r = br;
            }
        }
    }

    // Two crossing ground tunnels (seeded axis-aligned segments).
    {
        const uint64_t h = hash_cell(seed, ix, 0, iz, SALT_GARDEN_TUNNEL_X);
        const int32_t a0 = cellx + 6 + (int32_t)((h >> 0) % 8);
        const int32_t a1 = a0 + 26 + (int32_t)((h >> 8) % 9);
        const int32_t ty = 1 + (int32_t)((h >> 16) % 3);
        const int32_t tz = cellz + 5 + (int32_t)((h >> 24) % 38);
        const int32_t tr = 1 + (int32_t)((h >> 32) & 1);
        garden_add_carve(gc, 0, a0, a1, ty, tz, tr, x0, x1, y0, y1, z0, z1);
    }
    {
        const uint64_t h = hash_cell(seed, ix, 0, iz, SALT_GARDEN_TUNNEL_Z);
        const int32_t a0 = cellz + 6 + (int32_t)((h >> 0) % 8);
        const int32_t a1 = a0 + 26 + (int32_t)((h >> 8) % 9);
        const int32_t ty = 1 + (int32_t)((h >> 16) % 3);
        const int32_t tx = cellx + 5 + (int32_t)((h >> 24) % 38);
        const int32_t tr = 1 + (int32_t)((h >> 32) & 1);
        garden_add_carve(gc, 1, a0, a1, ty, tx, tr, x0, x1, y0, y1, z0, z1);
    }
    // A seeded vertical shaft opening the ground to a random height.
    {
        const uint64_t h = hash_cell(seed, ix, 0, iz, SALT_GARDEN_SHAFT);
        const int32_t sx = cellx + 5 + (int32_t)((h >> 0) % 38);
        const int32_t sz = cellz + 5 + (int32_t)((h >> 12) % 38);
        const int32_t hmax = 14 + (int32_t)((h >> 24) % 13);
        const int32_t sr = 2 + (int32_t)((h >> 32) & 1);
        garden_add_carve(gc, 2, sx, sz, hmax, 0, sr, x0, x1, y0, y1, z0, z1);
    }
}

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
                               int32_t ground_h, const GardenChunk& gc,
                               bool& base_hit, bool& top_hit,
                               bool& carve_hit, bool& detail_hit,
                               uint8_t& base_mat) {
    base_mat = MAT_STONE;
    // Seeded undulating ground from y=0 to ground_h (1..4).
    const bool ground = (wy >= 0 && wy <= ground_h);
    base_hit = ground;
    top_hit = (wy == ground_h);

    // Solid blobs; top-facing shell gets grass.  A short root column
    // connects each blob to the ground so the main shapes form one
    // reachable component.  Roots use MAT_BARK above the ground.
    bool blob_hit = false;
    bool root_hit = false;
    for (int i = 0; i < gc.nb; ++i) {
        const GardenBlob& bl = gc.blobs[i];
        const int64_t dx = wx - bl.x;
        const int64_t dy = wy - bl.y;
        const int64_t dz = wz - bl.z;
        const int64_t r = bl.r;
        const int64_t d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= r * r) {
            blob_hit = true;
            if (d2 > (r - 1) * (r - 1) && dy > 0 &&
                3 * dy * dy > dx * dx + dz * dz)
                top_hit = true;
        }
        if (wy >= 0 && wy <= bl.y) {
            const int64_t rr = bl.root_r;
            if (dx * dx + dz * dz <= rr * rr) root_hit = true;
        }
    }

    bool debris_hit = false;
    for (int i = 0; i < gc.nd; ++i) {
        const GardenDebris& d = gc.debris[i];
        const int64_t dx = wx - d.x;
        const int64_t dy = wy - d.y;
        const int64_t dz = wz - d.z;
        const int64_t r = d.r;
        if (dx * dx + dy * dy + dz * dz <= r * r) {
            debris_hit = true;
            break;
        }
    }
    if (blob_hit || root_hit || debris_hit) base_hit = true;
    if (root_hit && !blob_hit && !ground && !debris_hit) base_mat = MAT_BARK;

    // Seeded tunnels/shafts.  Root columns stay solid so blobs keep their
    // connection to the ground even when a tunnel or shaft crosses them.
    bool carve = false;
    if (wy >= 0) {
        for (int i = 0; i < gc.nv; ++i) {
            const GardenCarve& cv = gc.carves[i];
            if (cv.axis == 0) {
                if (wx >= cv.a0 && wx <= cv.a1) {
                    const int64_t dy = wy - cv.b;
                    const int64_t dz = wz - cv.c;
                    if (dy * dy + dz * dz <= cv.r2) carve = true;
                }
            } else if (cv.axis == 1) {
                if (wz >= cv.a0 && wz <= cv.a1) {
                    const int64_t dy = wy - cv.b;
                    const int64_t dx = wx - cv.c;
                    if (dy * dy + dx * dx <= cv.r2) carve = true;
                }
            } else {
                if (wy <= cv.b) {
                    const int64_t dx = wx - cv.a0;
                    const int64_t dz = wz - cv.a1;
                    if (dx * dx + dz * dz <= cv.r2) carve = true;
                }
            }
        }
    }
    if (root_hit) carve = false;
    carve_hit = carve;

    for (int i = 0; i < gc.nc; ++i) {
        const GardenCap& c = gc.caps[i];
        const int64_t dx = wx - c.x;
        const int64_t dy = wy - c.y;
        const int64_t dz = wz - c.z;
        const int64_t r = c.r;
        if (dx * dx + dy * dy + dz * dz <= r * r) {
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

static uint32_t emit_garden_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    const int64_t x0 = cx * 16, x1 = x0 + 15;
    const int64_t y0 = cy * 16, y1 = y0 + 15;
    const int64_t z0 = cz * 16, z1 = z0 + 15;
    // Garden features live in y-cell [0, 47] (debris up to y=44).
    if (y1 < 0 || y0 > 47) return 0;

    GardenChunk gc;
    gc.nb = gc.nc = gc.nd = gc.nv = 0;
    const int64_t ix_min = floor_div(x0 - GARDEN_MARGIN, GARDEN_CELL);
    const int64_t ix_max = floor_div(x1 + GARDEN_MARGIN, GARDEN_CELL);
    const int64_t iz_min = floor_div(z0 - GARDEN_MARGIN, GARDEN_CELL);
    const int64_t iz_max = floor_div(z1 + GARDEN_MARGIN, GARDEN_CELL);
    for (int64_t ix = ix_min; ix <= ix_max; ++ix)
        for (int64_t iz = iz_min; iz <= iz_max; ++iz)
            garden_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, gc);

    int8_t ground_h[256];
    if (y1 >= 0 && y0 <= 4) {
        for (int lx = 0; lx < 16; ++lx)
            for (int lz = 0; lz < 16; ++lz)
                ground_h[lx * 16 + lz] =
                    (int8_t)garden_ground_height(x0 + lx, z0 + lz, seed);
    } else {
        for (int i = 0; i < 256; ++i) ground_h[i] = 0;
    }

    for (int lx = 0; lx < 16; ++lx) {
        const int64_t wx = x0 + lx;
        for (int ly = 0; ly < 16; ++ly) {
            const int64_t wy = y0 + ly;
            for (int lz = 0; lz < 16; ++lz) {
                const int64_t wz = z0 + lz;
                bool base_hit = false, top_hit = false;
                bool carve_hit = false, detail_hit = false;
                uint8_t base_mat = MAT_STONE;
                eval_garden(wx, wy, wz, ground_h[lx * 16 + lz], gc,
                            base_hit, top_hit, carve_hit, detail_hit, base_mat);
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

static uint32_t emit_primitives_chunk(int64_t cx, int64_t cy, int64_t cz,
                                      uint64_t seed, uint32_t preset,
                                      uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    if (preset >= CSG_PRESET_COUNT) preset = CSG_GARDEN;
    if (preset == CSG_GARDEN)
        return emit_garden_chunk(cx, cy, cz, seed, counts);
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
