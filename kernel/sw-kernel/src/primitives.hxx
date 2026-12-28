#ifndef WFC3D_PRIMITIVES_HXX_
#define WFC3D_PRIMITIVES_HXX_

#include "layers.hxx"

namespace layers {

// --- synthetic primitives (no WFC, no canopy) -----------------------------
// A deliberately tiny integer-only source for the "LNH-only" ablation mode.
// The kernel emits four sparse layers (BASE/TOP/CARVE/DETAIL) from a CSG
// preset; the host never uploads voxels in this mode.  The presets are
// independent of the WFC tileset preset.  All four are seeded and hashed per
// 48x48 macro-cell (non-periodic, seam-consistent, pure functions of
// (seed, cx, cy, cz)).  Presets:
//   0 garden   seeded rooted blobs, moss caps, tunnels and floating rocks;
//              elaborate floating garden islands continue upward forever
//   1 spires   rolling ground, hash towers/arches/rings/bridges and debris;
//              elaborate floating ruin islands continue upward forever
//   2 caverns  seeded strata, 3D tunnel lattice, chambers, shafts, pillars and
//              debris; strata/tunnels/chambers continue downward forever
//   3 crystals chalk crystal clusters, rolling ground, moss caps and debris;
//              elaborate floating crystal clusters continue upward forever
// The floating sky structures live in 48x48x48 macro-cells starting above the
// old surface ceilings; chunks inside one macro-cell evaluate the same hashed
// object (no feature-list caps), so independently streamed chunks seam.

static const uint32_t CSG_GARDEN   = 0;
static const uint32_t CSG_SPIRES   = 1;
static const uint32_t CSG_CAVERNS  = 2;
static const uint32_t CSG_CRYSTALS = 3;
static const uint32_t CSG_PRESET_COUNT = 4;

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

static inline bool ellipsoid_hit(int64_t dx, int64_t dy, int64_t dz,
                                 int32_t rh, int32_t rv) {
    const int64_t rh2 = (int64_t)rh * rh;
    const int64_t rv2 = (int64_t)rv * rv;
    return (dx * dx + dz * dz) * rv2 + dy * dy * rh2 <= rh2 * rv2;
}

// True on the upper shell of an ellipsoid (the voxel above is outside).
static inline bool ellipsoid_top(int64_t dx, int64_t dy, int64_t dz,
                                 int32_t rh, int32_t rv) {
    if (dy < 0) return false;
    const int64_t rh2 = (int64_t)rh * rh;
    const int64_t rv2 = (int64_t)rv * rv;
    const int64_t R2 = rh2 * rv2;
    const int64_t here = (dx * dx + dz * dz) * rv2 + dy * dy * rh2;
    const int64_t up = (dx * dx + dz * dz) * rv2 + (dy + 1) * (dy + 1) * rh2;
    return here <= R2 && up > R2;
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

// --- seeded connectivity for spires / caverns / crystals --------------------
// All three remaining CSG presets are pure deterministic functions of
// (seed, cx, cy, cz), with no periodic wrap and no sequential RNG state.
// Each preset uses a 48x48 x/z macro-cell grid hashed from (seed, cell, salt);
// every feature is generated once per cell and culled against the chunk's
// bounding box.  A feature crossing a chunk face is generated identically by
// both chunks, so independently streamed chunks seam together.  Math is
// integer-only and the per-chunk feature lists live in a small stack struct.

static const int32_t CSG_CELL = 48;

// Smooth seeded ground surface: integer value noise in 0..7 on a 32x32
// hash lattice.  Pure function of (wx, wz, seed, salt), non-periodic.
static inline int32_t seeded_hill32(int64_t wx, int64_t wz, uint64_t seed,
                                    uint64_t salt) {
    const int32_t G = 32;
    const int64_t ix = floor_div(wx, G);
    const int64_t iz = floor_div(wz, G);
    const int32_t u = (int32_t)(wx - ix * G);
    const int32_t v = (int32_t)(wz - iz * G);
    const int32_t h00 = (int32_t)(hash_cell(seed, ix, 0, iz, salt) & 7);
    const int32_t h10 = (int32_t)(hash_cell(seed, ix + 1, 0, iz, salt) & 7);
    const int32_t h01 = (int32_t)(hash_cell(seed, ix, 0, iz + 1, salt) & 7);
    const int32_t h11 = (int32_t)(hash_cell(seed, ix + 1, 0, iz + 1,
                                            salt) & 7);
    const int32_t top = h00 * (G - u) * (G - v) +
                        h10 * u * (G - v) +
                        h01 * (G - u) * v +
                        h11 * u * v;
    return top / (G * G);
}

static inline int64_t iabs64(int64_t v) { return v < 0 ? -v : v; }

struct Tower { int32_t x, z, h, r, leanx, leanz; };
struct Ring { int32_t x, z, r_in, r_out, y0, y1; };
struct Sphere { int32_t x, y, z, r; };
struct Capsule { int32_t ax, ay, az, dx, dy, dz, len2, r2; };
struct Shaft { int32_t x, z, r2; };
struct Crystal { int32_t x, z, r; };

static inline void add_capsule(Capsule* arr, int32_t& n, int32_t maxn,
                               int32_t ax, int32_t ay, int32_t az,
                               int32_t bx, int32_t by, int32_t bz,
                               int32_t r,
                               int64_t x0, int64_t x1, int64_t y0,
                               int64_t y1, int64_t z0, int64_t z1) {
    const int32_t minx = (ax < bx ? ax : bx) - r;
    const int32_t maxx = (ax > bx ? ax : bx) + r;
    const int32_t miny = (ay < by ? ay : by) - r;
    const int32_t maxy = (ay > by ? ay : by) + r;
    const int32_t minz = (az < bz ? az : bz) - r;
    const int32_t maxz = (az > bz ? az : bz) + r;
    if (!garden_overlaps(minx, maxx, miny, maxy, minz, maxz,
                         x0, x1, y0, y1, z0, z1))
        return;
    if (n >= maxn) return;
    Capsule& c = arr[n++];
    c.ax = ax; c.ay = ay; c.az = az;
    c.dx = bx - ax; c.dy = by - ay; c.dz = bz - az;
    c.len2 = (int32_t)((int64_t)c.dx * c.dx +
                       (int64_t)c.dy * c.dy +
                       (int64_t)c.dz * c.dz);
    c.r2 = r * r;
}

static inline bool capsule_hit(const Capsule& c, int64_t wx, int64_t wy,
                               int64_t wz) {
    const int64_t px = wx - c.ax;
    const int64_t py = wy - c.ay;
    const int64_t pz = wz - c.az;
    const int64_t dot = px * c.dx + py * c.dy + pz * c.dz;
    if (c.len2 == 0 || dot <= 0) {
        return px * px + py * py + pz * pz <= (int64_t)c.r2;
    }
    if (dot >= c.len2) {
        const int64_t qx = px - c.dx;
        const int64_t qy = py - c.dy;
        const int64_t qz = pz - c.dz;
        return qx * qx + qy * qy + qz * qz <= (int64_t)c.r2;
    }
    const int64_t p2 = px * px + py * py + pz * pz;
    return p2 * c.len2 - dot * dot <= (int64_t)c.r2 * c.len2;
}

static inline void add_sphere(Sphere* arr, int32_t& n, int32_t maxn,
                              int32_t x, int32_t y, int32_t z, int32_t r,
                              int64_t x0, int64_t x1, int64_t y0,
                              int64_t y1, int64_t z0, int64_t z1) {
    if (!garden_overlaps(x - r, x + r, y - r, y + r, z - r, z + r,
                         x0, x1, y0, y1, z0, z1))
        return;
    if (n >= maxn) return;
    Sphere& s = arr[n++];
    s.x = x; s.y = y; s.z = z; s.r = r;
}

static inline bool sphere_hit(const Sphere& s, int64_t wx, int64_t wy,
                              int64_t wz) {
    const int64_t dx = wx - s.x;
    const int64_t dy = wy - s.y;
    const int64_t dz = wz - s.z;
    return dx * dx + dy * dy + dz * dz <= (int64_t)s.r * s.r;
}

static inline void add_tower(Tower* arr, int32_t& n, int32_t maxn,
                             const Tower& t,
                             int64_t x0, int64_t x1, int64_t y0,
                             int64_t y1, int64_t z0, int64_t z1) {
    const int32_t lx = t.leanx < 0 ? t.leanx : 0;
    const int32_t hx = t.leanx > 0 ? t.leanx : 0;
    const int32_t lz = t.leanz < 0 ? t.leanz : 0;
    const int32_t hz = t.leanz > 0 ? t.leanz : 0;
    if (!garden_overlaps(t.x + lx - t.r, t.x + hx + t.r,
                         -1, t.h + 2,
                         t.z + lz - t.r, t.z + hz + t.r,
                         x0, x1, y0, y1, z0, z1))
        return;
    if (n >= maxn) return;
    arr[n++] = t;
}

static inline int32_t tower_cx(const Tower& t, int32_t y) {
    return t.x + (int32_t)(((int64_t)t.leanx * y) / t.h);
}
static inline int32_t tower_cz(const Tower& t, int32_t y) {
    return t.z + (int32_t)(((int64_t)t.leanz * y) / t.h);
}

static inline bool tower_hit(const Tower& t, int64_t wx, int64_t wy,
                             int64_t wz, bool& top_hit) {
    if (wy < -1 || wy > t.h) return false;
    const int32_t y = wy < 0 ? 0 : (int32_t)wy;
    const int32_t cx = tower_cx(t, y);
    const int32_t cz = tower_cz(t, y);
    int32_t r = t.r - (int32_t)(((int64_t)y * (t.r - 2)) / t.h);
    if (r < 1) r = 1;
    const int64_t dx = wx - cx;
    const int64_t dz = wz - cz;
    if (dx * dx + dz * dz > (int64_t)r * r) return false;
    if (wy >= t.h - 1) top_hit = true;
    return true;
}

static inline void add_ring(Ring* arr, int32_t& n, int32_t maxn,
                            int32_t x, int32_t z, int32_t r_in,
                            int32_t r_out, int32_t y0r, int32_t y1r,
                            int64_t x0, int64_t x1, int64_t y0,
                            int64_t y1, int64_t z0, int64_t z1) {
    if (!garden_overlaps(x - r_out, x + r_out, y0r, y1r,
                         z - r_out, z + r_out,
                         x0, x1, y0, y1, z0, z1))
        return;
    if (n >= maxn) return;
    Ring& r = arr[n++];
    r.x = x; r.z = z; r.r_in = r_in; r.r_out = r_out;
    r.y0 = y0r; r.y1 = y1r;
}

static inline void add_shaft(Shaft* arr, int32_t& n, int32_t maxn,
                             int32_t x, int32_t z, int32_t r,
                             int64_t x0, int64_t x1, int64_t y0,
                             int64_t y1, int64_t z0, int64_t z1) {
    if (!garden_overlaps(x - r, x + r, (int32_t)y0, (int32_t)y1,
                         z - r, z + r, x0, x1, y0, y1, z0, z1))
        return;
    if (n >= maxn) return;
    Shaft& s = arr[n++];
    s.x = x; s.z = z; s.r2 = r * r;
}

static inline void add_crystal(Crystal* arr, int32_t& n, int32_t maxn,
                               int32_t x, int32_t z, int32_t r,
                               int64_t x0, int64_t x1, int64_t y0,
                               int64_t y1, int64_t z0, int64_t z1) {
    const int32_t half = r / 3 + 2;
    if (!garden_overlaps(x - half, x + half, 1, 2 * r + 3,
                         z - half, z + half,
                         x0, x1, y0, y1, z0, z1))
        return;
    if (n >= maxn) return;
    Crystal& c = arr[n++];
    c.x = x; c.z = z; c.r = r;
}

// --- spires ----------------------------------------------------------------
static const uint64_t SALT_SPIRE_GROUND   = 0x8101ull;
static const uint64_t SALT_SPIRE_TOWER    = 0x8202ull;
static const uint64_t SALT_SPIRE_BRIDGE   = 0x8303ull;
static const uint64_t SALT_SPIRE_RING     = 0x8404ull;
static const uint64_t SALT_SPIRE_ARCH     = 0x8505ull;
static const uint64_t SALT_SPIRE_DEBRIS   = 0x8606ull;

static const int32_t SPIRE_MAX_TOWERS   = 16;
static const int32_t SPIRE_MAX_CAPSULES = 32;
static const int32_t SPIRE_MAX_RINGS    = 8;
static const int32_t SPIRE_MAX_DEBRIS   = 20;

static const int32_t SPIRE_SLOT_X[4] = { 12, 36, 24, 24 };
static const int32_t SPIRE_SLOT_Z[4] = { 24, 24, 12, 36 };

struct SpireChunk {
    int32_t nt, nc, nr, nd;
    Tower towers[SPIRE_MAX_TOWERS];
    Capsule capsules[SPIRE_MAX_CAPSULES];
    Ring rings[SPIRE_MAX_RINGS];
    Sphere debris[SPIRE_MAX_DEBRIS];
};

static inline void spires_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                      int64_t x0, int64_t x1, int64_t y0,
                                      int64_t y1, int64_t z0, int64_t z1,
                                      SpireChunk& sc) {
    const int32_t cellx = (int32_t)(ix * CSG_CELL);
    const int32_t cellz = (int32_t)(iz * CSG_CELL);
    Tower ts[4];
    bool pres[4];

    for (int slot = 0; slot < 4; ++slot) {
        const uint64_t h = hash_cell(seed, ix, slot, iz, SALT_SPIRE_TOWER);
        pres[slot] = false;
        if ((h & 3) == 0) continue;
        Tower t;
        t.x = cellx + SPIRE_SLOT_X[slot] +
              (int32_t)((h >> 8) % 9) - 4;
        t.z = cellz + SPIRE_SLOT_Z[slot] +
              (int32_t)((h >> 16) % 9) - 4;
        t.h = 28 + (int32_t)((h >> 24) % 31);       // 28..58
        t.r = 4 + (int32_t)((h >> 32) & 3);         // 4..7
        t.leanx = (int32_t)((h >> 36) % 17) - 8;    // -8..8
        t.leanz = (int32_t)((h >> 44) % 17) - 8;
        ts[slot] = t;
        pres[slot] = true;
        add_tower(sc.towers, sc.nt, SPIRE_MAX_TOWERS, t,
                  x0, x1, y0, y1, z0, z1);
    }

    // Bridges between opposite present towers (hash-selected).
    for (int pi = 0; pi < 2; ++pi) {
        const int a = pi * 2;
        const int b = pi * 2 + 1;
        if (!pres[a] || !pres[b]) continue;
        const uint64_t hb = hash_cell(seed, ix, 10 + pi, iz,
                                      SALT_SPIRE_BRIDGE);
        if ((hb & 3) == 0) continue;
        const int32_t minh = ts[a].h < ts[b].h ? ts[a].h : ts[b].h;
        const int32_t yb = minh * (40 + (int32_t)((hb >> 8) % 31)) / 100;
        const int32_t ax = tower_cx(ts[a], yb);
        const int32_t az = tower_cz(ts[a], yb);
        const int32_t bx = tower_cx(ts[b], yb);
        const int32_t bz = tower_cz(ts[b], yb);
        const int32_t rad = 2 + (int32_t)((hb >> 16) & 1);
        add_capsule(sc.capsules, sc.nc, SPIRE_MAX_CAPSULES,
                    ax, yb, az, bx, yb, bz, rad,
                    x0, x1, y0, y1, z0, z1);
    }

    // Hash-selected stone ring around a present tower, with two crossing
    // spokes so the ring stays anchored to the tower.
    {
        const uint64_t hr = hash_cell(seed, ix, 20, iz, SALT_SPIRE_RING);
        if ((hr & 1) == 0) {
            int chosen = -1;
            for (int k = 0; k < 4; ++k) {
                const int s = (int)((hr >> (8 + 2 * k)) & 3);
                if (pres[s]) { chosen = s; break; }
            }
            if (chosen >= 0) {
                const Tower& t = ts[chosen];
                int32_t max_yr = t.h - 6;
                if (max_yr > 26) max_yr = 26;
                if (max_yr >= 12) {
                    const int32_t yr = 12 + (int32_t)((hr >> 20) %
                                                      (uint64_t)(max_yr - 11));
                    const int32_t R = t.r + 5 +
                                      (int32_t)((hr >> 28) & 3);
                    const int32_t ym = yr + 1;
                    const int32_t rx = tower_cx(t, ym);
                    const int32_t rz = tower_cz(t, ym);
                    add_ring(sc.rings, sc.nr, SPIRE_MAX_RINGS,
                             rx, rz, R - 1, R + 1, yr, yr + 2,
                             x0, x1, y0, y1, z0, z1);
                    add_capsule(sc.capsules, sc.nc, SPIRE_MAX_CAPSULES,
                                rx - R, ym, rz, rx + R, ym, rz, 1,
                                x0, x1, y0, y1, z0, z1);
                    add_capsule(sc.capsules, sc.nc, SPIRE_MAX_CAPSULES,
                                rx, ym, rz - R, rx, ym, rz + R, 1,
                                x0, x1, y0, y1, z0, z1);
                }
            }
        }
    }

    // Hash-selected ground-anchored arch (4 capsule segments).
    {
        const uint64_t ha = hash_cell(seed, ix, 30, iz, SALT_SPIRE_ARCH);
        if ((ha & 1) == 0) {
            const int32_t along_x = (int32_t)((ha >> 4) & 1);
            const int32_t a = 8 + (int32_t)((ha >> 8) % 7);
            const int32_t b = 34 + (int32_t)((ha >> 12) % 7);
            const int32_t o = 10 + (int32_t)((ha >> 16) % 29);
            const int32_t peak = 12 + (int32_t)((ha >> 24) % 13);
            int32_t p0x, p0z, p4x, p4z;
            if (along_x) {
                p0x = cellx + a; p0z = cellz + o;
                p4x = cellx + b; p4z = cellz + o;
            } else {
                p0x = cellx + o; p0z = cellz + a;
                p4x = cellx + o; p4z = cellz + b;
            }
            const int32_t p1x = p0x + (p4x - p0x) / 4;
            const int32_t p1z = p0z + (p4z - p0z) / 4;
            const int32_t p2x = p0x + (p4x - p0x) / 2;
            const int32_t p2z = p0z + (p4z - p0z) / 2;
            const int32_t p3x = p0x + (3 * (p4x - p0x)) / 4;
            const int32_t p3z = p0z + (3 * (p4z - p0z)) / 4;
            const int32_t y1a = (peak * 3) / 4;
            add_capsule(sc.capsules, sc.nc, SPIRE_MAX_CAPSULES,
                        p0x, 0, p0z, p1x, y1a, p1z, 2,
                        x0, x1, y0, y1, z0, z1);
            add_capsule(sc.capsules, sc.nc, SPIRE_MAX_CAPSULES,
                        p1x, y1a, p1z, p2x, peak, p2z, 2,
                        x0, x1, y0, y1, z0, z1);
            add_capsule(sc.capsules, sc.nc, SPIRE_MAX_CAPSULES,
                        p2x, peak, p2z, p3x, y1a, p3z, 2,
                        x0, x1, y0, y1, z0, z1);
            add_capsule(sc.capsules, sc.nc, SPIRE_MAX_CAPSULES,
                        p3x, y1a, p3z, p4x, 0, p4z, 2,
                        x0, x1, y0, y1, z0, z1);
        }
    }

    // Floating debris above every tower/cap (detached for BFS pruning).
    for (int d = 0; d < 4; ++d) {
        const uint64_t h = hash_cell(seed, ix, 40 + d, iz,
                                     SALT_SPIRE_DEBRIS);
        if (d == 3 && (h & 1)) continue;
        const int32_t bx = cellx + 4 + (int32_t)((h >> 4) % 40);
        const int32_t bz = cellz + 4 + (int32_t)((h >> 14) % 40);
        const int32_t by = 67 + (int32_t)((h >> 24) % 8);
        const int32_t br = 1 + (int32_t)((h >> 36) & 1);
        add_sphere(sc.debris, sc.nd, SPIRE_MAX_DEBRIS,
                   bx, by, bz, br, x0, x1, y0, y1, z0, z1);
    }
}

static inline void eval_spires(int64_t wx, int64_t wy, int64_t wz,
                               int32_t gh, const SpireChunk& sc,
                               bool& base_hit, bool& top_hit,
                               bool& carve_hit, bool& detail_hit,
                               uint8_t& base_mat) {
    (void)carve_hit;
    base_mat = MAT_STONE;
    if (wy >= -8 && wy <= gh) {
        base_hit = true;
        if (wy == gh) top_hit = true;
    }
    for (int i = 0; i < sc.nt; ++i) {
        const Tower& t = sc.towers[i];
        if (tower_hit(t, wx, wy, wz, top_hit)) base_hit = true;
        const int64_t dx = wx - (t.x + t.leanx);
        const int64_t dy = wy - t.h;
        const int64_t dz = wz - (t.z + t.leanz);
        if (dx * dx + dy * dy + dz * dz <= 4) detail_hit = true;
    }
    for (int i = 0; i < sc.nc; ++i) {
        if (capsule_hit(sc.capsules[i], wx, wy, wz)) base_hit = true;
    }
    for (int i = 0; i < sc.nr; ++i) {
        const Ring& r = sc.rings[i];
        if (wy < r.y0 || wy > r.y1) continue;
        const int64_t dx = wx - r.x;
        const int64_t dz = wz - r.z;
        const int64_t d2 = dx * dx + dz * dz;
        if (d2 >= (int64_t)r.r_in * r.r_in &&
            d2 <= (int64_t)r.r_out * r.r_out) {
            base_hit = true;
            if (wy == r.y1) top_hit = true;
        }
    }
    for (int i = 0; i < sc.nd; ++i) {
        if (sphere_hit(sc.debris[i], wx, wy, wz)) base_hit = true;
    }
}

// --- caverns ---------------------------------------------------------------
// Strata, the 3D tunnel-node lattice and chambers continue downward without
// a floor.  The lattice is evaluated directly per voxel from hashed 48^3
// cells (no per-chunk feature lists, so no cap truncation/seam mismatch):
// a node in cell (ix,iy,iz) may connect to +x/+y/+z neighbour nodes; a voxel
// only needs its own cell (outgoing edges/chambers) plus the -x/-y/-z cells
// (incoming edges).  Vertical cell origin is shifted by CAVE_Y_SHIFT so the
// shallow cave band still sits around y=-24..+15.
static const uint64_t SALT_CAVE_GROUND   = 0x9101ull;
static const uint64_t SALT_CAVE_NODE     = 0x9202ull;
static const uint64_t SALT_CAVE_EDGE_X   = 0x9303ull;
static const uint64_t SALT_CAVE_EDGE_Y   = 0x9405ull;
static const uint64_t SALT_CAVE_EDGE_Z   = 0x9404ull;
static const uint64_t SALT_CAVE_CHAMBER  = 0x9505ull;
static const uint64_t SALT_CAVE_SHAFT    = 0x9606ull;
static const uint64_t SALT_CAVE_PILLAR   = 0x9707ull;
static const uint64_t SALT_CAVE_DEBRIS   = 0x9808ull;

static const int32_t CAVE_Y_SHIFT = -24;
static const int32_t CAVE_MAX_SHAFTS  = 8;
static const int32_t CAVE_MAX_PILLARS = 16;
static const int32_t CAVE_MAX_DEBRIS  = 20;

struct CaveChunk {
    int32_t nsh, np, nd;
    Shaft shafts[CAVE_MAX_SHAFTS];
    Tower pillars[CAVE_MAX_PILLARS];
    Sphere debris[CAVE_MAX_DEBRIS];
};

static inline void cave_node3(uint64_t seed, int64_t ix, int64_t iy,
                              int64_t iz,
                              int32_t& nx, int32_t& ny, int32_t& nz) {
    const uint64_t h = hash_cell(seed, ix, iy, iz, SALT_CAVE_NODE);
    nx = (int32_t)(ix * CSG_CELL) + 8 + (int32_t)(h & 31);
    ny = (int32_t)(iy * CSG_CELL + CAVE_Y_SHIFT) + 8 +
         (int32_t)((h >> 8) & 31);
    nz = (int32_t)(iz * CSG_CELL) + 8 + (int32_t)((h >> 16) & 31);
}

static inline bool cave_edge_capsule_hit(int32_t ax, int32_t ay, int32_t az,
                                         int32_t bx, int32_t by, int32_t bz,
                                         int32_t r, int64_t wx, int64_t wy,
                                         int64_t wz) {
    Capsule c;
    c.ax = ax; c.ay = ay; c.az = az;
    c.dx = bx - ax; c.dy = by - ay; c.dz = bz - az;
    c.len2 = (int32_t)((int64_t)c.dx * c.dx +
                       (int64_t)c.dy * c.dy +
                       (int64_t)c.dz * c.dz);
    c.r2 = r * r;
    return capsule_hit(c, wx, wy, wz);
}

// Test one outgoing edge of a cell along axis 0=x, 1=y, 2=z.
static inline bool cave_edge_axis_hit(uint64_t seed, int64_t ix, int64_t iy,
                                      int64_t iz, int axis,
                                      int32_t ax, int32_t ay, int32_t az,
                                      int64_t wx, int64_t wy, int64_t wz) {
    uint64_t h;
    if (axis == 0) h = hash_cell(seed, ix, iy, iz, SALT_CAVE_EDGE_X);
    else if (axis == 1) h = hash_cell(seed, ix, iy, iz, SALT_CAVE_EDGE_Y);
    else h = hash_cell(seed, ix, iy, iz, SALT_CAVE_EDGE_Z);
    if ((h & 3) == 0) return false;
    int32_t bx, by, bz;
    if (axis == 0) cave_node3(seed, ix + 1, iy, iz, bx, by, bz);
    else if (axis == 1) cave_node3(seed, ix, iy + 1, iz, bx, by, bz);
    else cave_node3(seed, ix, iy, iz + 1, bx, by, bz);
    const int32_t r = 2 + (int32_t)((h >> 8) & 1);
    return cave_edge_capsule_hit(ax, ay, az, bx, by, bz, r, wx, wy, wz);
}

static inline void eval_caverns_lattice(uint64_t seed, int64_t wx,
                                        int64_t wy, int64_t wz,
                                        bool& carve_hit) {
    const int64_t ix = floor_div(wx, CSG_CELL);
    const int64_t iy = floor_div(wy - CAVE_Y_SHIFT, CSG_CELL);
    const int64_t iz = floor_div(wz, CSG_CELL);
    int32_t ax, ay, az, bx, by, bz;
    cave_node3(seed, ix, iy, iz, ax, ay, az);
    if (cave_edge_axis_hit(seed, ix, iy, iz, 0, ax, ay, az, wx, wy, wz) ||
        cave_edge_axis_hit(seed, ix, iy, iz, 1, ax, ay, az, wx, wy, wz) ||
        cave_edge_axis_hit(seed, ix, iy, iz, 2, ax, ay, az, wx, wy, wz)) {
        carve_hit = true;
        return;
    }
    cave_node3(seed, ix - 1, iy, iz, bx, by, bz);
    if (cave_edge_axis_hit(seed, ix - 1, iy, iz, 0, bx, by, bz,
                           wx, wy, wz)) {
        carve_hit = true;
        return;
    }
    cave_node3(seed, ix, iy - 1, iz, bx, by, bz);
    if (cave_edge_axis_hit(seed, ix, iy - 1, iz, 1, bx, by, bz,
                           wx, wy, wz)) {
        carve_hit = true;
        return;
    }
    cave_node3(seed, ix, iy, iz - 1, bx, by, bz);
    if (cave_edge_axis_hit(seed, ix, iy, iz - 1, 2, bx, by, bz,
                           wx, wy, wz)) {
        carve_hit = true;
        return;
    }

    // Chambers stay inside their own cell (centre 8..39, radius <= 8).
    const int32_t cellx = (int32_t)(ix * CSG_CELL);
    const int32_t celly = (int32_t)(iy * CSG_CELL + CAVE_Y_SHIFT);
    const int32_t cellz = (int32_t)(iz * CSG_CELL);
    for (int slot = 0; slot < 3; ++slot) {
        const uint64_t h = hash_cell(seed, ix, iy, iz,
                                     SALT_CAVE_CHAMBER + (uint64_t)slot);
        if ((h & 3) == 0) continue;
        const int32_t cx = cellx + 8 + (int32_t)((h >> 4) % 32);
        const int32_t cy = celly + 8 + (int32_t)((h >> 10) % 32);
        const int32_t cz = cellz + 8 + (int32_t)((h >> 16) % 32);
        const int32_t rh = 4 + (int32_t)((h >> 22) % 5);
        const int32_t rv = 4 + (int32_t)((h >> 27) % 5);
        if (ellipsoid_hit(wx - cx, wy - cy, wz - cz, rh, rv)) {
            carve_hit = true;
            return;
        }
    }
}

static inline void caverns_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                       int64_t x0, int64_t x1, int64_t y0,
                                       int64_t y1, int64_t z0, int64_t z1,
                                       CaveChunk& cc) {
    const int32_t cellx = (int32_t)(ix * CSG_CELL);
    const int32_t cellz = (int32_t)(iz * CSG_CELL);

    // Hash-placed vertical shaft opening the caves to the surface.  Shafts
    // continue downward with the infinite strata; only x/z cells that
    // overlap the chunk are needed (all features stay inside their cell).
    {
        const uint64_t h = hash_cell(seed, ix, 120, iz, SALT_CAVE_SHAFT);
        if (y0 <= 13 && (h & 1) == 0) {
            const int32_t sx = cellx + 8 + (int32_t)((h >> 8) % 32);
            const int32_t sz = cellz + 8 + (int32_t)((h >> 16) % 32);
            const int32_t sr = 2 + (int32_t)((h >> 24) & 1);
            add_shaft(cc.shafts, cc.nsh, CAVE_MAX_SHAFTS,
                      sx, sz, sr, x0, x1, y0, y1, z0, z1);
        }
    }

    // Hash-placed tapered rock pillars rising out of the ground.
    for (int slot = 0; slot < 3; ++slot) {
        const uint64_t h = hash_cell(seed, ix, 140 + slot, iz,
                                     SALT_CAVE_PILLAR);
        if ((h & 3) == 0) continue;
        Tower t;
        t.x = cellx + 8 + (int32_t)((h >> 4) % 32);
        t.z = cellz + 8 + (int32_t)((h >> 10) % 32);
        t.h = 24 + (int32_t)((h >> 16) % 15);      // 24..38
        t.r = 3 + (int32_t)((h >> 24) & 3);        // 3..6
        t.leanx = 0; t.leanz = 0;
        add_tower(cc.pillars, cc.np, CAVE_MAX_PILLARS, t,
                  x0, x1, y0, y1, z0, z1);
    }

    // Floating debris above the pillars/caps (detached for BFS pruning).
    for (int d = 0; d < 4; ++d) {
        const uint64_t h = hash_cell(seed, ix, 160 + d, iz,
                                     SALT_CAVE_DEBRIS);
        if (d == 3 && (h & 1)) continue;
        const int32_t bx = cellx + 4 + (int32_t)((h >> 4) % 40);
        const int32_t bz = cellz + 4 + (int32_t)((h >> 14) % 40);
        const int32_t by = 51 + (int32_t)((h >> 24) % 8);
        const int32_t br = 1 + (int32_t)((h >> 32) & 1);
        add_sphere(cc.debris, cc.nd, CAVE_MAX_DEBRIS,
                   bx, by, bz, br, x0, x1, y0, y1, z0, z1);
    }
}

static inline void eval_caverns(uint64_t seed, int64_t wx, int64_t wy,
                                int64_t wz, int32_t gh, const CaveChunk& cc,
                                bool& base_hit, bool& top_hit,
                                bool& carve_hit, bool& detail_hit,
                                uint8_t& base_mat) {
    base_mat = MAT_STONE;
    const bool in_strata = (wy <= gh);
    if (in_strata) {
        base_hit = true;
        if (wy == gh) top_hit = true;
    }
    for (int i = 0; i < cc.np; ++i) {
        const Tower& t = cc.pillars[i];
        if (tower_hit(t, wx, wy, wz, top_hit)) base_hit = true;
        const int64_t dx = wx - t.x;
        const int64_t dy = wy - t.h;
        const int64_t dz = wz - t.z;
        if (dx * dx + dy * dy + dz * dz <= 4) detail_hit = true;
    }
    for (int i = 0; i < cc.nd; ++i) {
        if (sphere_hit(cc.debris[i], wx, wy, wz)) base_hit = true;
    }
    bool carve = false;
    if (in_strata) {
        for (int i = 0; i < cc.nsh; ++i) {
            const Shaft& s = cc.shafts[i];
            const int64_t dx = wx - s.x;
            const int64_t dz = wz - s.z;
            if (dx * dx + dz * dz <= (int64_t)s.r2) {
                carve = true;
                break;
            }
        }
        if (!carve) eval_caverns_lattice(seed, wx, wy, wz, carve);
    }
    carve_hit = carve;
}

// --- crystals --------------------------------------------------------------
static const uint64_t SALT_CRYSTAL_GROUND = 0xA101ull;
static const uint64_t SALT_CRYSTAL        = 0xA202ull;
static const uint64_t SALT_CRYSTAL_SAT    = 0xA303ull;
static const uint64_t SALT_CRYSTAL_DEBRIS = 0xA404ull;

static const int32_t CRYSTAL_MAX_CRYSTALS = 48;
static const int32_t CRYSTAL_MAX_DEBRIS   = 20;

static const int32_t CRYSTAL_SLOT_X[5] = { 16, 32, 16, 32, 24 };
static const int32_t CRYSTAL_SLOT_Z[5] = { 16, 16, 32, 32, 24 };

struct CrystalChunk {
    int32_t nc, nd;
    Crystal crystals[CRYSTAL_MAX_CRYSTALS];
    Sphere debris[CRYSTAL_MAX_DEBRIS];
};

static inline void crystals_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                        int64_t x0, int64_t x1, int64_t y0,
                                        int64_t y1, int64_t z0, int64_t z1,
                                        CrystalChunk& cc) {
    const int32_t cellx = (int32_t)(ix * CSG_CELL);
    const int32_t cellz = (int32_t)(iz * CSG_CELL);

    for (int slot = 0; slot < 5; ++slot) {
        const uint64_t h = hash_cell(seed, ix, 200 + slot, iz,
                                     SALT_CRYSTAL);
        const bool present = (slot == 4) ? ((h & 1) == 0)
                                         : ((h & 7) != 0);
        if (!present) continue;
        const int32_t cx = cellx + CRYSTAL_SLOT_X[slot] +
                           (int32_t)((h >> 8) % 13) - 6;
        const int32_t cz = cellz + CRYSTAL_SLOT_Z[slot] +
                           (int32_t)((h >> 16) % 13) - 6;
        const int32_t cr = 8 + (int32_t)((h >> 24) % 13);     // 8..20
        add_crystal(cc.crystals, cc.nc, CRYSTAL_MAX_CRYSTALS,
                    cx, cz, cr, x0, x1, y0, y1, z0, z1);

        // Optional smaller satellite shard in the same cluster.
        const uint64_t hs = hash_cell(seed, ix, 220 + slot, iz,
                                      SALT_CRYSTAL_SAT);
        if ((hs & 1) == 0) {
            const int32_t sx = cx + (int32_t)((hs >> 8) % 11) - 5;
            const int32_t sz = cz + (int32_t)((hs >> 14) % 11) - 5;
            const int32_t sr = 4 + (int32_t)((hs >> 20) % 5);  // 4..8
            add_crystal(cc.crystals, cc.nc, CRYSTAL_MAX_CRYSTALS,
                        sx, sz, sr, x0, x1, y0, y1, z0, z1);
        }
    }

    // Floating diamond shards above the tallest crystal caps.
    for (int d = 0; d < 4; ++d) {
        const uint64_t h = hash_cell(seed, ix, 240 + d, iz,
                                     SALT_CRYSTAL_DEBRIS);
        if (d == 3 && (h & 1)) continue;
        const int32_t bx = cellx + 4 + (int32_t)((h >> 4) % 40);
        const int32_t bz = cellz + 4 + (int32_t)((h >> 14) % 40);
        const int32_t by = 52 + (int32_t)((h >> 24) % 8);
        const int32_t br = 1 + (int32_t)((h >> 32) & 1);
        add_sphere(cc.debris, cc.nd, CRYSTAL_MAX_DEBRIS,
                   bx, by, bz, br, x0, x1, y0, y1, z0, z1);
    }
}

static inline void eval_crystals(int64_t wx, int64_t wy, int64_t wz,
                                 int32_t gh, const CrystalChunk& cc,
                                 bool& base_hit, bool& top_hit,
                                 bool& carve_hit, bool& detail_hit,
                                 uint8_t& base_mat) {
    (void)carve_hit;
    base_mat = MAT_STONE;
    if (wy >= -6 && wy <= gh) {
        base_hit = true;
        if (wy == gh) top_hit = true;
    }
    for (int i = 0; i < cc.nc; ++i) {
        const Crystal& c = cc.crystals[i];
        const int64_t dx = wx - c.x;
        const int64_t dz = wz - c.z;
        const int64_t cy = (int64_t)c.r + 1;
        const int64_t dy = wy - cy;
        const int64_t dist = 3 * (iabs64(dx) + iabs64(dz)) + iabs64(dy);
        if (dist <= c.r) {
            base_hit = true;
            base_mat = MAT_CHALK;
        }
        const int64_t ty = wy - (2 * (int64_t)c.r + 1);
        if (dx * dx + ty * ty + dz * dz <= 4) detail_hit = true;
    }
    for (int i = 0; i < cc.nd; ++i) {
        const Sphere& d = cc.debris[i];
        const int64_t dx = wx - d.x;
        const int64_t dy = wy - d.y;
        const int64_t dz = wz - d.z;
        const int64_t dist = iabs64(dx) + iabs64(dy) + iabs64(dz);
        if (dist <= d.r) {
            base_hit = true;
            base_mat = MAT_CHALK;
        }
    }
}

// --- infinite upward floating structures -----------------------------------
// High-altitude chunks are grouped into hashed 48x48x48 sky cells.  Each cell
// holds one elaborate floating object; all its geometry stays strictly inside
// the cell, so a chunk (16 divides 48 and every sky grid is chunk-aligned)
// evaluates one cell with no feature lists/caps.  The objects emit into all
// four LNH layers and go through the same OR/NOT/OR CSG composition.
static const int32_t SKY_CELL = 48;
static const int32_t SKY_GARDEN_START = 48;   // chunk cy >= 3
static const int32_t SKY_SPIRE_START = 80;    // chunk cy >= 5
static const int32_t SKY_CRYSTAL_START = 64;  // chunk cy >= 4

static const uint64_t SALT_SKY_BODY          = 0xB100ull;
static const uint64_t SALT_SKY_GARDEN_VINE   = 0xB201ull;
static const uint64_t SALT_SKY_GARDEN_CAP    = 0xB202ull;
static const uint64_t SALT_SKY_SPIRE         = 0xB203ull;
static const uint64_t SALT_SKY_SPIRE_RING    = 0xB204ull;
static const uint64_t SALT_SKY_CRYSTAL       = 0xB205ull;

struct SkyBody {
    int32_t x, y, z, rh, rv;
    int32_t axis, ty, tperp, tr;
    Sphere bits[2];
};

struct SkyGarden {
    SkyBody b;
    int32_t vx[2], vz[2], vlen[2];
    int32_t capx, capy, capz, capr;
};

struct SkySpire {
    SkyBody b;
    int32_t tower_base, tower_top, tower_r, leanx, leanz;
    int32_t ring_y0, ring_y1, ring_r, has_ring;
};

struct SkyCrystal {
    SkyBody b;
    int32_t nc;
    int32_t cx[3], cz[3], cr[3], cbase[3];
};

union SkyObj {
    SkyGarden g;
    SkySpire s;
    SkyCrystal c;
};

static inline void sky_body_init(uint64_t seed, int64_t ix, int64_t iy,
                                 int64_t iz, int32_t cy0, int32_t yoff,
                                 uint64_t salt, SkyBody& b) {
    const uint64_t h = hash_cell(seed, ix, iy, iz, salt);
    const int32_t cx0 = (int32_t)(ix * SKY_CELL);
    const int32_t cz0 = (int32_t)(iz * SKY_CELL);
    b.x = cx0 + 24 + (int32_t)(h & 7) - 3;
    b.z = cz0 + 24 + (int32_t)((h >> 4) & 7) - 3;
    b.y = cy0 + yoff + (int32_t)((h >> 8) & 3) - 1;
    b.rh = 10 + (int32_t)((h >> 12) % 5);
    b.rv = 5 + (int32_t)((h >> 16) & 3);
    b.axis = (int32_t)((h >> 18) & 1);
    b.ty = b.y - 1 + (int32_t)((h >> 19) % 3) - 1;
    b.tperp = (int32_t)((h >> 22) % 7) - 3;
    b.tr = 2 + (int32_t)((h >> 26) & 1);
    for (int d = 0; d < 2; ++d) {
        const uint64_t hd = h >> (28 + d * 16);
        b.bits[d].x = cx0 + 8 + (int32_t)(hd & 31);
        b.bits[d].y = cy0 + 8 + (int32_t)((hd >> 5) & 31);
        b.bits[d].z = cz0 + 8 + (int32_t)((hd >> 10) & 31);
        b.bits[d].r = 1 + (int32_t)((hd >> 15) & 1);
    }
}

static inline void sky_body_eval(const SkyBody& b, int64_t wx, int64_t wy,
                                 int64_t wz, uint8_t bit_mat,
                                 bool& base_hit, bool& top_hit,
                                 bool& carve_hit, uint8_t& base_mat) {
    base_mat = MAT_STONE;
    const int64_t dx = wx - b.x;
    const int64_t dy = wy - b.y;
    const int64_t dz = wz - b.z;
    if (ellipsoid_hit(dx, dy, dz, b.rh, b.rv)) {
        base_hit = true;
        if (ellipsoid_top(dx, dy, dz, b.rh, b.rv)) top_hit = true;
        const int64_t tdy = wy - b.ty;
        if (b.axis == 0) {
            const int64_t tdz = wz - (b.z + b.tperp);
            if (iabs64(dx) <= b.rh + 1 &&
                tdy * tdy + tdz * tdz <= (int64_t)b.tr * b.tr)
                carve_hit = true;
        } else {
            const int64_t tdx = wx - (b.x + b.tperp);
            if (iabs64(dz) <= b.rh + 1 &&
                tdy * tdy + tdx * tdx <= (int64_t)b.tr * b.tr)
                carve_hit = true;
        }
    }
    for (int d = 0; d < 2; ++d) {
        const Sphere& s = b.bits[d];
        const int64_t rx = wx - s.x;
        const int64_t ry = wy - s.y;
        const int64_t rz = wz - s.z;
        if (rx * rx + ry * ry + rz * rz <= (int64_t)s.r * s.r) {
            base_hit = true;
            base_mat = bit_mat;
        }
    }
}

static inline void sky_garden_init(uint64_t seed, int64_t ix, int64_t iy,
                                   int64_t iz, SkyGarden& g) {
    const int32_t cy0 = (int32_t)(SKY_GARDEN_START + iy * SKY_CELL);
    sky_body_init(seed, ix, iy, iz, cy0, 25,
                  SALT_SKY_BODY + CSG_GARDEN, g.b);
    for (int d = 0; d < 2; ++d) {
        const uint64_t hv = hash_cell(seed, ix, iy, iz,
                                      SALT_SKY_GARDEN_VINE + (uint64_t)d);
        const uint64_t span = (uint64_t)(2 * g.b.rh + 1);
        g.vx[d] = g.b.x + (int32_t)((hv >> 0) % span) - g.b.rh;
        g.vz[d] = g.b.z + (int32_t)((hv >> 8) % span) - g.b.rh;
        g.vlen[d] = 5 + (int32_t)((hv >> 16) % 5);
    }
    const uint64_t hc = hash_cell(seed, ix, iy, iz, SALT_SKY_GARDEN_CAP);
    g.capx = g.b.x + (int32_t)((hc >> 0) % 9) - 4;
    g.capy = g.b.y + g.b.rv - 1 + (int32_t)((hc >> 8) % 3) - 1;
    g.capz = g.b.z + (int32_t)((hc >> 12) % 9) - 4;
    g.capr = 2;
}

static inline void eval_sky_garden(int64_t wx, int64_t wy, int64_t wz,
                                   const SkyGarden& g,
                                   bool& base_hit, bool& top_hit,
                                   bool& carve_hit, bool& detail_hit,
                                   uint8_t& base_mat) {
    sky_body_eval(g.b, wx, wy, wz, MAT_STONE, base_hit, top_hit,
                  carve_hit, base_mat);
    for (int d = 0; d < 2; ++d) {
        const int64_t vx = wx - g.vx[d];
        const int64_t vz = wz - g.vz[d];
        const int64_t bottom = (int64_t)g.b.y - g.b.rv - g.vlen[d];
        if (vx * vx + vz * vz <= 1 && wy >= bottom &&
            wy <= (int64_t)g.b.y - g.b.rv + 1)
            detail_hit = true;
    }
    const int64_t mx = wx - g.capx;
    const int64_t my = wy - g.capy;
    const int64_t mz = wz - g.capz;
    if (mx * mx + my * my + mz * mz <= (int64_t)g.capr * g.capr)
        detail_hit = true;
}

static inline void sky_spire_init(uint64_t seed, int64_t ix, int64_t iy,
                                  int64_t iz, SkySpire& g) {
    const int32_t cy0 = (int32_t)(SKY_SPIRE_START + iy * SKY_CELL);
    sky_body_init(seed, ix, iy, iz, cy0, 12,
                  SALT_SKY_BODY + CSG_SPIRES, g.b);
    const uint64_t h = hash_cell(seed, ix, iy, iz, SALT_SKY_SPIRE);
    g.tower_base = g.b.y + g.b.rv - 2;
    const int32_t th = 12 + (int32_t)((h >> 0) % 10);
    g.tower_top = g.tower_base + th;
    g.tower_r = 4 + (int32_t)((h >> 4) & 3);
    g.leanx = (int32_t)((h >> 8) % 7) - 3;
    g.leanz = (int32_t)((h >> 12) % 7) - 3;
    const uint64_t hr = hash_cell(seed, ix, iy, iz, SALT_SKY_SPIRE_RING);
    g.has_ring = ((hr & 1) == 0) ? 1 : 0;
    g.ring_r = g.tower_r + 3 + (int32_t)((hr >> 8) & 3);
    g.ring_y0 = g.tower_base + (th * 2) / 3;
    g.ring_y1 = g.ring_y0 + 2;
}

static inline void eval_sky_spire(int64_t wx, int64_t wy, int64_t wz,
                                  const SkySpire& g,
                                  bool& base_hit, bool& top_hit,
                                  bool& carve_hit, bool& detail_hit,
                                  uint8_t& base_mat) {
    sky_body_eval(g.b, wx, wy, wz, MAT_STONE, base_hit, top_hit,
                  carve_hit, base_mat);
    const int64_t th = (int64_t)g.tower_top - g.tower_base;
    if (wy >= g.tower_base && wy <= g.tower_top) {
        const int64_t ty = wy - g.tower_base;
        const int64_t ddx = wx - (g.b.x + ((int64_t)g.leanx * ty) / th);
        const int64_t ddz = wz - (g.b.z + ((int64_t)g.leanz * ty) / th);
        int64_t rr = g.tower_r - (ty * (g.tower_r - 2)) / th;
        if (rr < 1) rr = 1;
        const int64_t d2 = ddx * ddx + ddz * ddz;
        if (d2 <= rr * rr) {
            base_hit = true;
            if (wy >= g.tower_top - 1) top_hit = true;
        }
        if (g.has_ring && wy >= g.ring_y0 && wy <= g.ring_y1) {
            const int64_t r_in = g.ring_r - 1;
            const int64_t r_out = g.ring_r + 1;
            if (d2 >= r_in * r_in && d2 <= r_out * r_out) {
                base_hit = true;
                if (wy == g.ring_y1) top_hit = true;
            }
        }
    }
    const int64_t mx = wx - (g.b.x + g.leanx);
    const int64_t my = wy - g.tower_top;
    const int64_t mz = wz - (g.b.z + g.leanz);
    if (mx * mx + my * my + mz * mz <= 4) detail_hit = true;
}

static inline void sky_crystal_init(uint64_t seed, int64_t ix, int64_t iy,
                                    int64_t iz, SkyCrystal& g) {
    const int32_t cy0 = (int32_t)(SKY_CRYSTAL_START + iy * SKY_CELL);
    sky_body_init(seed, ix, iy, iz, cy0, 12,
                  SALT_SKY_BODY + CSG_CRYSTALS, g.b);
    g.nc = 0;
    for (int slot = 0; slot < 3; ++slot) {
        const uint64_t hs = hash_cell(seed, ix, iy, iz,
                                      SALT_SKY_CRYSTAL + (uint64_t)slot);
        if (slot != 0 && (hs & 3) == 0) continue;
        const int32_t i = g.nc++;
        g.cr[i] = 5 + (int32_t)((hs >> 8) % 6);
        g.cbase[i] = g.b.y + g.b.rv - 2 + (int32_t)((hs >> 16) % 3) - 1;
        g.cx[i] = g.b.x + (int32_t)((hs >> 20) % 17) - 8;
        g.cz[i] = g.b.z + (int32_t)((hs >> 28) % 17) - 8;
    }
}

static inline void eval_sky_crystal(int64_t wx, int64_t wy, int64_t wz,
                                    const SkyCrystal& g,
                                    bool& base_hit, bool& top_hit,
                                    bool& carve_hit, bool& detail_hit,
                                    uint8_t& base_mat) {
    sky_body_eval(g.b, wx, wy, wz, MAT_CHALK, base_hit, top_hit,
                  carve_hit, base_mat);
    for (int i = 0; i < g.nc; ++i) {
        const int64_t cdx = wx - g.cx[i];
        const int64_t cdz = wz - g.cz[i];
        const int64_t cy = (int64_t)g.cbase[i] + g.cr[i];
        const int64_t cdy = wy - cy;
        if (3 * (iabs64(cdx) + iabs64(cdz)) + iabs64(cdy) <= g.cr[i]) {
            base_hit = true;
            base_mat = MAT_CHALK;
        }
        const int64_t ty = wy - (g.cbase[i] + 2 * (int64_t)g.cr[i] + 1);
        if (cdx * cdx + ty * ty + cdz * cdz <= 4) detail_hit = true;
    }
}

__attribute__((noinline))
static uint32_t emit_sky_chunk(int64_t cx, int64_t cy, int64_t cz,
                               uint64_t seed, uint32_t preset,
                               uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    const int64_t x0 = cx * 16, y0 = cy * 16, z0 = cz * 16;
    const int64_t ix = floor_div(x0, SKY_CELL);
    const int64_t iz = floor_div(z0, SKY_CELL);
    const int32_t start = (preset == CSG_GARDEN) ? SKY_GARDEN_START :
                          (preset == CSG_SPIRES) ? SKY_SPIRE_START :
                                                   SKY_CRYSTAL_START;
    const int64_t iy = floor_div(y0 - start, SKY_CELL);
    SkyObj o;
    if (preset == CSG_GARDEN) sky_garden_init(seed, ix, iy, iz, o.g);
    else if (preset == CSG_SPIRES) sky_spire_init(seed, ix, iy, iz, o.s);
    else sky_crystal_init(seed, ix, iy, iz, o.c);
    for (int lx = 0; lx < 16; ++lx) {
        const int64_t wx = x0 + lx;
        for (int ly = 0; ly < 16; ++ly) {
            const int64_t wy = y0 + ly;
            for (int lz = 0; lz < 16; ++lz) {
                const int64_t wz = z0 + lz;
                bool base_hit = false, top_hit = false;
                bool carve_hit = false, detail_hit = false;
                uint8_t base_mat = MAT_STONE;
                if (preset == CSG_GARDEN)
                    eval_sky_garden(wx, wy, wz, o.g, base_hit, top_hit,
                                    carve_hit, detail_hit, base_mat);
                else if (preset == CSG_SPIRES)
                    eval_sky_spire(wx, wy, wz, o.s, base_hit, top_hit,
                                   carve_hit, detail_hit, base_mat);
                else
                    eval_sky_crystal(wx, wy, wz, o.c, base_hit, top_hit,
                                     carve_hit, detail_hit, base_mat);
                emit_voxel_layers(cx, cy, cz, lx, ly, lz,
                                  base_hit, base_mat, top_hit,
                                  carve_hit, detail_hit, counts);
            }
        }
    }
    lnh_sync();
    return counts[0] + counts[1] + counts[2] + counts[3];
}

__attribute__((noinline))
static uint32_t emit_spires_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    const int64_t x0 = cx * 16, x1 = x0 + 15;
    const int64_t y0 = cy * 16, y1 = y0 + 15;
    const int64_t z0 = cz * 16, z1 = z0 + 15;
    if (y1 < -8) return 0;
    if (y0 >= SKY_SPIRE_START)
        return emit_sky_chunk(cx, cy, cz, seed, CSG_SPIRES, counts);

    SpireChunk sc;
    sc.nt = sc.nc = sc.nr = sc.nd = 0;
    const int64_t ix_min = floor_div(x0 - 16, CSG_CELL);
    const int64_t ix_max = floor_div(x1 + 16, CSG_CELL);
    const int64_t iz_min = floor_div(z0 - 16, CSG_CELL);
    const int64_t iz_max = floor_div(z1 + 16, CSG_CELL);
    for (int64_t ix = ix_min; ix <= ix_max; ++ix)
        for (int64_t iz = iz_min; iz <= iz_max; ++iz)
            spires_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, sc);

    int8_t ground_h[256];
    if (y1 >= -8 && y0 <= 8) {
        for (int lx = 0; lx < 16; ++lx)
            for (int lz = 0; lz < 16; ++lz)
                ground_h[lx * 16 + lz] = (int8_t)(
                    1 + seeded_hill32(x0 + lx, z0 + lz, seed,
                                      SALT_SPIRE_GROUND));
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
                eval_spires(wx, wy, wz, ground_h[lx * 16 + lz], sc,
                            base_hit, top_hit, carve_hit, detail_hit,
                            base_mat);
                emit_voxel_layers(cx, cy, cz, lx, ly, lz,
                                  base_hit, base_mat, top_hit,
                                  carve_hit, detail_hit, counts);
            }
        }
    }
    lnh_sync();
    return counts[0] + counts[1] + counts[2] + counts[3];
}

__attribute__((noinline))
static uint32_t emit_caverns_chunk(int64_t cx, int64_t cy, int64_t cz,
                                   uint64_t seed, uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    const int64_t x0 = cx * 16, x1 = x0 + 15;
    const int64_t y0 = cy * 16, y1 = y0 + 15;
    const int64_t z0 = cz * 16, z1 = z0 + 15;
    if (y0 > 60) return 0;

    CaveChunk cc;
    cc.nsh = cc.np = cc.nd = 0;
    const int64_t ix_min = floor_div(x0, CSG_CELL);
    const int64_t ix_max = floor_div(x1, CSG_CELL);
    const int64_t iz_min = floor_div(z0, CSG_CELL);
    const int64_t iz_max = floor_div(z1, CSG_CELL);
    for (int64_t ix = ix_min; ix <= ix_max; ++ix)
        for (int64_t iz = iz_min; iz <= iz_max; ++iz)
            caverns_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, cc);

    int8_t ground_h[256];
    if (y1 < 6) {
        // Entirely below every possible ground height (6..13): all strata.
        for (int i = 0; i < 256; ++i) ground_h[i] = 13;
    } else if (y0 > 13) {
        for (int i = 0; i < 256; ++i) ground_h[i] = 0;
    } else {
        for (int lx = 0; lx < 16; ++lx)
            for (int lz = 0; lz < 16; ++lz)
                ground_h[lx * 16 + lz] = (int8_t)(
                    6 + seeded_hill32(x0 + lx, z0 + lz, seed,
                                      SALT_CAVE_GROUND));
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
                eval_caverns(seed, wx, wy, wz, ground_h[lx * 16 + lz], cc,
                             base_hit, top_hit, carve_hit, detail_hit,
                             base_mat);
                emit_voxel_layers(cx, cy, cz, lx, ly, lz,
                                  base_hit, base_mat, top_hit,
                                  carve_hit, detail_hit, counts);
            }
        }
    }
    lnh_sync();
    return counts[0] + counts[1] + counts[2] + counts[3];
}

__attribute__((noinline))
static uint32_t emit_crystals_chunk(int64_t cx, int64_t cy, int64_t cz,
                                    uint64_t seed, uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    const int64_t x0 = cx * 16, x1 = x0 + 15;
    const int64_t y0 = cy * 16, y1 = y0 + 15;
    const int64_t z0 = cz * 16, z1 = z0 + 15;
    if (y1 < -6) return 0;
    if (y0 >= SKY_CRYSTAL_START)
        return emit_sky_chunk(cx, cy, cz, seed, CSG_CRYSTALS, counts);

    CrystalChunk cc;
    cc.nc = cc.nd = 0;
    const int64_t ix_min = floor_div(x0 - 8, CSG_CELL);
    const int64_t ix_max = floor_div(x1 + 8, CSG_CELL);
    const int64_t iz_min = floor_div(z0 - 8, CSG_CELL);
    const int64_t iz_max = floor_div(z1 + 8, CSG_CELL);
    for (int64_t ix = ix_min; ix <= ix_max; ++ix)
        for (int64_t iz = iz_min; iz <= iz_max; ++iz)
            crystals_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, cc);

    int8_t ground_h[256];
    if (y1 >= -6 && y0 <= 9) {
        for (int lx = 0; lx < 16; ++lx)
            for (int lz = 0; lz < 16; ++lz)
                ground_h[lx * 16 + lz] = (int8_t)(
                    2 + seeded_hill32(x0 + lx, z0 + lz, seed,
                                      SALT_CRYSTAL_GROUND));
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
                eval_crystals(wx, wy, wz, ground_h[lx * 16 + lz], cc,
                              base_hit, top_hit, carve_hit, detail_hit,
                              base_mat);
                emit_voxel_layers(cx, cy, cz, lx, ly, lz,
                                  base_hit, base_mat, top_hit,
                                  carve_hit, detail_hit, counts);
            }
        }
    }
    lnh_sync();
    return counts[0] + counts[1] + counts[2] + counts[3];
}

static uint32_t emit_garden_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    const int64_t x0 = cx * 16, x1 = x0 + 15;
    const int64_t y0 = cy * 16, y1 = y0 + 15;
    const int64_t z0 = cz * 16, z1 = z0 + 15;
    // Surface garden features live in y-cell [0, 47] (debris up to y=44);
    // chunks from y=48 upward use elaborate floating sky islands.
    if (y1 < 0) return 0;
    if (y0 >= SKY_GARDEN_START)
        return emit_sky_chunk(cx, cy, cz, seed, CSG_GARDEN, counts);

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
                emit_voxel_layers(cx, cy, cz, lx, ly, lz,
                                  base_hit, base_mat, top_hit,
                                  carve_hit, detail_hit, counts);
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
    if (preset == CSG_SPIRES)
        return emit_spires_chunk(cx, cy, cz, seed, counts);
    if (preset == CSG_CAVERNS)
        return emit_caverns_chunk(cx, cy, cz, seed, counts);
    return emit_crystals_chunk(cx, cy, cz, seed, counts);
}

}  // namespace layers

#endif
