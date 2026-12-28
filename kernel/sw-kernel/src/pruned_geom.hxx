#ifndef WFC3D_PRUNED_GEOM_HXX_
#define WFC3D_PRUNED_GEOM_HXX_

#include "primitives.hxx"

namespace layers {

// --- pruned-mode candidate geometry (separate from primitives) ------------
// The ``pruned`` world mode has its own set of integer CSG presets.  Each
// preset builds a dense seeded candidate scaffold/network that is rooted in
// the ground and crosses chunk faces, then carves/erodes it so selected
// interior pieces are severed.  The existing LNH BFS pass on FINAL deletes
// everything that is no longer reachable from ground or chunk-boundary seeds.
//
// Presets:
//   0 lattice  dense orthogonal space-frame columns/beams/nodes + eroded voids
//   1 roots    rooted trunks, forked tendrils, bridges and root bulbs
//   2 coral    branching chalk coral trunks, bulb heads and eroded voids
//   3 ruins    blocky wall panels, columns and lintel beams + eroded voids
//
// Everything is a pure deterministic function of (seed, cx, cy, cz) and the
// world coordinates: macro-cell features are hashed per 48x48 cell and culled
// to the chunk bounds; per-chunk interior islands stay strictly inside local
// coordinates 1..14 (solid shape plus erosion moat) so they never affect a
// shared chunk face; the legacy surface spine is a function of (seed, cx, cz)
// and spans whole vertical chunk faces identically on both sides, while a
// separate erosion-protected trunk continues upward forever and carries
// hashed high-altitude branches above PRUNED_SKY_START.  Math is integer-only
// (no FPU) and all feature lists live in one small stack struct.

static const uint32_t PRUNED_LATTICE = 0;
static const uint32_t PRUNED_ROOTS   = 1;
static const uint32_t PRUNED_CORAL   = 2;
static const uint32_t PRUNED_RUINS   = 3;
static const uint32_t PRUNED_PRESET_COUNT = 4;

static const int32_t PRUNED_CELL = 48;
static const int32_t PRUNED_MARGIN = 16;
static const int32_t PRUNED_SKY_START = 64;  // high scaffold chunks start here

static const int32_t PRUNED_MAX_CAPS = 24;
static const int32_t PRUNED_MAX_SPHS = 10;
static const int32_t PRUNED_MAX_BOXS = 6;
static const int32_t PRUNED_MAX_CCAPS = 8;
static const int32_t PRUNED_MAX_CSPHS = 8;
static const int32_t PRUNED_MAX_ISPH = 3;

struct PrunedBox { int32_t x0, y0, z0, x1, y1, z1; };
struct PrunedIslandSph { Sphere s; int32_t cut; };

struct PrunedChunk {
    int32_t ncap, nsph, nbox;
    int32_t nccap, ncsph;
    int32_t nisph;
    int32_t spine_x, spine_z, spine_r, spine_top;
    int32_t trunk_x, trunk_z, trunk_r;
    int32_t moss_phase;
    Capsule caps[PRUNED_MAX_CAPS];
    Sphere sphs[PRUNED_MAX_SPHS];
    PrunedBox boxes[PRUNED_MAX_BOXS];
    Capsule ccaps[PRUNED_MAX_CCAPS];
    Sphere csphs[PRUNED_MAX_CSPHS];
    PrunedIslandSph isph[PRUNED_MAX_ISPH];
};

static const uint64_t SALT_PR_SPINE      = 0xC801ull;
static const uint64_t SALT_PR_ISLAND     = 0xC802ull;
static const uint64_t SALT_PR_HIGH       = 0xC810ull;

// --- shared helpers --------------------------------------------------------
static inline void add_pbox(PrunedBox* arr, int32_t& n, int32_t maxn,
                            int32_t x0, int32_t y0, int32_t z0,
                            int32_t x1, int32_t y1, int32_t z1,
                            int64_t cx0, int64_t cx1, int64_t cy0,
                            int64_t cy1, int64_t cz0, int64_t cz1) {
    if (x0 > x1) { const int32_t t = x0; x0 = x1; x1 = t; }
    if (y0 > y1) { const int32_t t = y0; y0 = y1; y1 = t; }
    if (z0 > z1) { const int32_t t = z0; z0 = z1; z1 = t; }
    if (!garden_overlaps(x0, x1, y0, y1, z0, z1,
                         cx0, cx1, cy0, cy1, cz0, cz1))
        return;
    if (n >= maxn) return;
    PrunedBox& b = arr[n++];
    b.x0 = x0; b.y0 = y0; b.z0 = z0;
    b.x1 = x1; b.y1 = y1; b.z1 = z1;
}

static inline bool pbox_hit(const PrunedBox& b, int64_t wx, int64_t wy,
                            int64_t wz) {
    return wx >= b.x0 && wx <= b.x1 &&
           wy >= b.y0 && wy <= b.y1 &&
           wz >= b.z0 && wz <= b.z1;
}

static inline void pruned_anchor3(uint64_t seed, int64_t ix, int64_t iz,
                                  int32_t slot, uint64_t salt,
                                  int32_t& x, int32_t& z) {
    const uint64_t h = hash_cell(seed, ix, slot, iz, salt);
    const int32_t gx = (slot % 3) * 16 + 8;
    const int32_t gz = (slot / 3) * 16 + 8;
    x = (int32_t)(ix * PRUNED_CELL) + gx + ((int32_t)(h & 15) - 7);
    z = (int32_t)(iz * PRUNED_CELL) + gz + ((int32_t)((h >> 8) & 15) - 7);
}

static inline void pruned_anchor2(uint64_t seed, int64_t ix, int64_t iz,
                                  int32_t slot, uint64_t salt,
                                  int32_t& x, int32_t& z) {
    const uint64_t h = hash_cell(seed, ix, slot, iz, salt);
    const int32_t gx = (slot & 1) * 24 + 12;
    const int32_t gz = ((slot >> 1) & 1) * 24 + 12;
    x = (int32_t)(ix * PRUNED_CELL) + gx + ((int32_t)(h & 31) - 15) / 2;
    z = (int32_t)(iz * PRUNED_CELL) + gz +
        ((int32_t)((h >> 8) & 31) - 15) / 2;
}

static inline int32_t pruned_ground_h(int64_t wx, int64_t wz, uint64_t seed,
                                      uint64_t salt) {
    return (int32_t)(seeded_hill32(wx, wz, seed, salt) % 3);  // 0..2
}

static inline uint64_t pruned_ground_salt(uint32_t preset) {
    if (preset == PRUNED_LATTICE) return 0xC101ull;
    if (preset == PRUNED_ROOTS)   return 0xC201ull;
    if (preset == PRUNED_CORAL)   return 0xC301ull;
    return 0xC401ull;
}

static inline uint8_t pruned_solid_mat(uint32_t preset) {
    if (preset == PRUNED_ROOTS) return MAT_BARK;
    if (preset == PRUNED_CORAL) return MAT_CHALK;
    return MAT_STONE;
}

// Noinline feature-push wrappers keep the per-preset gather code small in the
// 64 KB kernel image (the culling test lives in one shared copy).
static inline void pruned_capsule(PrunedChunk& pc, int32_t ax, int32_t ay,
                           int32_t az, int32_t bx, int32_t by, int32_t bz,
                           int32_t r, int64_t x0, int64_t x1, int64_t y0,
                           int64_t y1, int64_t z0, int64_t z1) {
    add_capsule(pc.caps, pc.ncap, PRUNED_MAX_CAPS,
                ax, ay, az, bx, by, bz, r, x0, x1, y0, y1, z0, z1);
}

static inline void pruned_sphere(PrunedChunk& pc, int32_t x, int32_t y, int32_t z,
                          int32_t r, int64_t x0, int64_t x1, int64_t y0,
                          int64_t y1, int64_t z0, int64_t z1) {
    add_sphere(pc.sphs, pc.nsph, PRUNED_MAX_SPHS,
               x, y, z, r, x0, x1, y0, y1, z0, z1);
}

static inline void pruned_box(PrunedChunk& pc, int32_t ax, int32_t ay, int32_t az,
                       int32_t bx, int32_t by, int32_t bz, int64_t x0,
                       int64_t x1, int64_t y0, int64_t y1, int64_t z0,
                       int64_t z1) {
    add_pbox(pc.boxes, pc.nbox, PRUNED_MAX_BOXS,
             ax, ay, az, bx, by, bz, x0, x1, y0, y1, z0, z1);
}

static inline void pruned_ccapsule(PrunedChunk& pc, int32_t ax, int32_t ay,
                            int32_t az, int32_t bx, int32_t by, int32_t bz,
                            int32_t r, int64_t x0, int64_t x1, int64_t y0,
                            int64_t y1, int64_t z0, int64_t z1) {
    add_capsule(pc.ccaps, pc.nccap, PRUNED_MAX_CCAPS,
                ax, ay, az, bx, by, bz, r, x0, x1, y0, y1, z0, z1);
}

static inline void pruned_csphere(PrunedChunk& pc, int32_t x, int32_t y, int32_t z,
                           int32_t r, int64_t x0, int64_t x1, int64_t y0,
                           int64_t y1, int64_t z0, int64_t z1) {
    add_sphere(pc.csphs, pc.ncsph, PRUNED_MAX_CSPHS,
               x, y, z, r, x0, x1, y0, y1, z0, z1);
}


// --- lattice: dense orthogonal truss grid, nodes and eroded voids ----------
static const uint64_t SALT_LAT_ANCHOR = 0xC102ull;
static const uint64_t SALT_LAT_COL    = 0xC103ull;
static const uint64_t SALT_LAT_EDGE_X = 0xC104ull;
static const uint64_t SALT_LAT_EDGE_Z = 0xC105ull;

__attribute__((noinline))
static void lattice_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                       int64_t x0, int64_t x1, int64_t y0,
                                       int64_t y1, int64_t z0, int64_t z1,
                                       PrunedChunk& pc) {
    int32_t ax[9], az[9], ah[9], ar[9];

    for (int slot = 0; slot < 9; ++slot) {
        pruned_anchor3(seed, ix, iz, slot, SALT_LAT_ANCHOR,
                       ax[slot], az[slot]);
        const uint64_t h = hash_cell(seed, ix, 100 + slot, iz, SALT_LAT_COL);
        ah[slot] = 16 + (int32_t)((h >> 4) % 36);       // 16..51
        ar[slot] = 1 + (int32_t)((h >> 12) & 1);        // 1..2
        pruned_capsule(pc,
                    ax[slot], 0, az[slot],
                    ax[slot], ah[slot], az[slot], ar[slot],
                    x0, x1, y0, y1, z0, z1);
        pruned_sphere(pc,
                   ax[slot], ah[slot], az[slot], ar[slot] + 1,
                   x0, x1, y0, y1, z0, z1);
    }

    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const int s = row * 3 + col;
            if (col < 2) {
                const int t = s + 1;
                const uint64_t he = hash_cell(seed, ix, 120 + s, iz,
                                              SALT_LAT_EDGE_X);
                if ((he & 3) != 0) {
                    int32_t minh = ah[s] < ah[t] ? ah[s] : ah[t];
                    if (minh > 6) {
                        const int32_t yb = 4 +
                            (int32_t)((he >> 8) % (uint64_t)(minh - 4));
                        const int32_t rad = 1 + (int32_t)((he >> 16) & 1);
                        pruned_capsule(pc,
                                    ax[s], yb, az[s], ax[t], yb, az[t], rad,
                                    x0, x1, y0, y1, z0, z1);
                    }
                }
            }
            if (row < 2) {
                const int t = s + 3;
                const uint64_t he = hash_cell(seed, ix, 150 + s, iz,
                                              SALT_LAT_EDGE_Z);
                if ((he & 3) != 0) {
                    int32_t minh = ah[s] < ah[t] ? ah[s] : ah[t];
                    if (minh > 6) {
                        const int32_t yb = 4 +
                            (int32_t)((he >> 8) % (uint64_t)(minh - 4));
                        const int32_t rad = 1 + (int32_t)((he >> 16) & 1);
                        pruned_capsule(pc,
                                    ax[s], yb, az[s], ax[t], yb, az[t], rad,
                                    x0, x1, y0, y1, z0, z1);
                    }
                }
            }
        }
    }

}

// --- roots: grounded trunks, forks, tendril bridges and root bulbs ---------
static const uint64_t SALT_ROOT_ANCHOR = 0xC202ull;
static const uint64_t SALT_ROOT_TRUNK  = 0xC203ull;
static const uint64_t SALT_ROOT_BRANCH = 0xC204ull;
static const uint64_t SALT_ROOT_BRIDGE = 0xC205ull;

__attribute__((noinline))
static void roots_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                     int64_t x0, int64_t x1, int64_t y0,
                                     int64_t y1, int64_t z0, int64_t z1,
                                     PrunedChunk& pc) {
    int32_t ax[4], az[4], ah[4], alx[4], alz[4];

    for (int slot = 0; slot < 4; ++slot) {
        pruned_anchor2(seed, ix, iz, slot, SALT_ROOT_ANCHOR,
                       ax[slot], az[slot]);
        const uint64_t h = hash_cell(seed, ix, 300 + slot, iz,
                                     SALT_ROOT_TRUNK);
        ah[slot] = 18 + (int32_t)((h >> 0) % 30);        // 18..47
        alx[slot] = (int32_t)((h >> 8) % 15) - 7;        // -7..7
        alz[slot] = (int32_t)((h >> 16) % 15) - 7;
        const int32_t r = 1 + (int32_t)((h >> 24) & 1);
        pruned_capsule(pc,
                    ax[slot], 0, az[slot],
                    ax[slot] + alx[slot], ah[slot],
                    az[slot] + alz[slot], r,
                    x0, x1, y0, y1, z0, z1);
        pruned_sphere(pc,
                   ax[slot] + alx[slot], ah[slot],
                   az[slot] + alz[slot],
                   1 + (int32_t)((h >> 26) & 1),
                   x0, x1, y0, y1, z0, z1);

        for (int b = 0; b < 2; ++b) {
            const uint64_t hb = hash_cell(seed, ix, 320 + slot * 2 + b, iz,
                                          SALT_ROOT_BRANCH + (uint64_t)b);
            const int32_t mx = ax[slot] + alx[slot] / 2;
            const int32_t my = ah[slot] / 2;
            const int32_t mz = az[slot] + alz[slot] / 2;
            const int32_t ex = mx + (int32_t)(hb % 21) - 10;
            const int32_t ey = my + 4 + (int32_t)((hb >> 8) % 11);
            const int32_t ez = mz + (int32_t)((hb >> 16) % 21) - 10;
            pruned_capsule(pc,
                        mx, my, mz, ex, ey, ez, 1,
                        x0, x1, y0, y1, z0, z1);
        }
    }

    static const int32_t pairs[4][2] = {
        {0, 1}, {2, 3}, {0, 2}, {1, 3}
    };
    for (int p = 0; p < 4; ++p) {
        const uint64_t hb = hash_cell(seed, ix, 340 + p, iz,
                                      SALT_ROOT_BRIDGE);
        if ((hb & 3) == 0) continue;
        const int a = pairs[p][0], b = pairs[p][1];
        const int32_t minh = ah[a] < ah[b] ? ah[a] : ah[b];
        if (minh < 8) continue;
        const int32_t yb = 4 + (int32_t)((hb >> 8) % (uint64_t)(minh - 4));
        const int32_t xa = ax[a] + (int32_t)(((int64_t)alx[a] * yb) / ah[a]);
        const int32_t za = az[a] + (int32_t)(((int64_t)alz[a] * yb) / ah[a]);
        const int32_t xb = ax[b] + (int32_t)(((int64_t)alx[b] * yb) / ah[b]);
        const int32_t zb = az[b] + (int32_t)(((int64_t)alz[b] * yb) / ah[b]);
        const int32_t rad = 1 + (int32_t)((hb >> 16) & 1);
        pruned_capsule(pc,
                    xa, yb, za, xb, yb, zb, rad,
                    x0, x1, y0, y1, z0, z1);
    }

}

// --- coral: branching chalk trunks, bulbs and eroded voids ----------------
static const uint64_t SALT_CORAL_ANCHOR = 0xC302ull;
static const uint64_t SALT_CORAL_TRUNK  = 0xC303ull;
static const uint64_t SALT_CORAL_BRANCH = 0xC304ull;

__attribute__((noinline))
static void coral_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                     int64_t x0, int64_t x1, int64_t y0,
                                     int64_t y1, int64_t z0, int64_t z1,
                                     PrunedChunk& pc) {

    for (int slot = 0; slot < 4; ++slot) {
        int32_t ax, az;
        pruned_anchor2(seed, ix, iz, slot, SALT_CORAL_ANCHOR, ax, az);
        const uint64_t h = hash_cell(seed, ix, 400 + slot, iz,
                                     SALT_CORAL_TRUNK);
        const int32_t ah = 14 + (int32_t)((h >> 0) % 24);   // 14..37
        const int32_t leanx = (int32_t)((h >> 8) % 13) - 6; // -6..6
        const int32_t leanz = (int32_t)((h >> 16) % 13) - 6;
        pruned_capsule(pc,
                    ax, 0, az, ax + leanx, ah, az + leanz, 2,
                    x0, x1, y0, y1, z0, z1);

        for (int b = 0; b < 2; ++b) {
            const uint64_t hb = hash_cell(seed, ix, 420 + slot * 2 + b, iz,
                                          SALT_CORAL_BRANCH + (uint64_t)b);
            const int32_t sy = (ah * 2) / 3;
            const int32_t sx = ax + (int32_t)(((int64_t)leanx * sy) / ah);
            const int32_t sz = az + (int32_t)(((int64_t)leanz * sy) / ah);
            const int32_t ex = sx + (int32_t)(hb % 17) - 8;
            const int32_t ey = sy + 3 + (int32_t)((hb >> 8) % 10);
            const int32_t ez = sz + (int32_t)((hb >> 16) % 17) - 8;
            pruned_capsule(pc,
                        sx, sy, sz, ex, ey, ez, 1,
                        x0, x1, y0, y1, z0, z1);
            pruned_sphere(pc,
                       ex, ey, ez, 1 + (int32_t)((hb >> 24) & 1),
                       x0, x1, y0, y1, z0, z1);
        }

    }

}

// --- ruins: blocky walls, columns and lintel beams -------------------------
static const uint64_t SALT_RUINS_ANCHOR = 0xC402ull;
static const uint64_t SALT_RUINS_WALL   = 0xC403ull;
static const uint64_t SALT_RUINS_PILLAR = 0xC404ull;
static const uint64_t SALT_RUINS_BEAM   = 0xC405ull;

__attribute__((noinline))
static void ruins_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                     int64_t x0, int64_t x1, int64_t y0,
                                     int64_t y1, int64_t z0, int64_t z1,
                                     PrunedChunk& pc) {
    int32_t ax[4], az[4], ph[4];

    for (int slot = 0; slot < 4; ++slot) {
        pruned_anchor2(seed, ix, iz, slot, SALT_RUINS_ANCHOR,
                       ax[slot], az[slot]);
        const uint64_t h = hash_cell(seed, ix, 500 + slot, iz,
                                     SALT_RUINS_WALL);
        const int32_t w = 8 + (int32_t)((h >> 0) % 5);       // 8..12
        const int32_t hh = 8 + (int32_t)((h >> 8) % 13);     // 8..20
        const int32_t t = 2 + (int32_t)((h >> 16) & 1);      // 2..3
        const bool along_x = ((h >> 18) & 1) == 0;
        int32_t bx0, bx1, bz0, bz1;
        if (along_x) {
            bx0 = ax[slot] - w / 2; bx1 = bx0 + w - 1;
            bz0 = az[slot] - t / 2; bz1 = bz0 + t - 1;
        } else {
            bz0 = az[slot] - w / 2; bz1 = bz0 + w - 1;
            bx0 = ax[slot] - t / 2; bx1 = bx0 + t - 1;
        }
        pruned_box(pc,
                 bx0, 0, bz0, bx1, hh - 1, bz1,
                 x0, x1, y0, y1, z0, z1);
        const uint64_t hp = hash_cell(seed, ix, 520 + slot, iz,
                                      SALT_RUINS_PILLAR);
        ph[slot] = 12 + (int32_t)((hp >> 0) % 25);           // 12..36
        const int32_t pr = 1 + (int32_t)((hp >> 8) & 1);
        pruned_capsule(pc,
                    ax[slot], 0, az[slot],
                    ax[slot], ph[slot], az[slot], pr,
                    x0, x1, y0, y1, z0, z1);
    }

    static const int32_t pairs[4][2] = {
        {0, 1}, {2, 3}, {0, 2}, {1, 3}
    };
    for (int p = 0; p < 4; ++p) {
        const uint64_t hb = hash_cell(seed, ix, 540 + p, iz,
                                      SALT_RUINS_BEAM);
        if ((hb & 3) == 0) continue;
        const int a = pairs[p][0], b = pairs[p][1];
        const int32_t minh = ph[a] < ph[b] ? ph[a] : ph[b];
        if (minh < 8) continue;
        const int32_t yb = 4 + (int32_t)((hb >> 8) % (uint64_t)(minh - 4));
        const int32_t rad = 1 + (int32_t)((hb >> 16) & 1);
        pruned_capsule(pc,
                    ax[a], yb, az[a], ax[b], yb, az[b], rad,
                    x0, x1, y0, y1, z0, z1);
    }

}

// Shared per-cell erosion: two hashed spherical pockets and one horizontal
// tunnel, with a preset-specific salt so each preset erodes differently.
__attribute__((noinline))
static void pruned_gather_erosion(uint64_t seed, int64_t ix, int64_t iz,
                                  uint32_t preset, int64_t x0, int64_t x1,
                                  int64_t y0, int64_t y1, int64_t z0,
                                  int64_t z1, PrunedChunk& pc) {
    const int32_t cellx = (int32_t)(ix * PRUNED_CELL);
    const int32_t cellz = (int32_t)(iz * PRUNED_CELL);
    const uint64_t salt = 0xD000ull + (uint64_t)preset * 0x20ull;
    for (int k = 0; k < 2; ++k) {
        const uint64_t h = hash_cell(seed, ix, 200 + k, iz, salt);
        const int32_t vx = cellx + 4 + (int32_t)((h >> 0) % 40);
        const int32_t vz = cellz + 4 + (int32_t)((h >> 8) % 40);
        const int32_t vy = 6 + (int32_t)((h >> 16) % 34);
        const int32_t vr = 2 + (int32_t)((h >> 24) % 3);
        pruned_csphere(pc, vx, vy, vz, vr, x0, x1, y0, y1, z0, z1);
    }
    {
        const uint64_t h = hash_cell(seed, ix, 220, iz, salt);
        const int32_t ty = 8 + (int32_t)((h >> 16) % 28);
        const int32_t other = 6 + (int32_t)((h >> 24) % 36);
        const int32_t a0 = (h & 1) ? (cellx + 2) : (cellz + 2);
        const int32_t a1 = a0 + 24 + (int32_t)((h >> 8) % 12);
        const int32_t tr = 2 + (int32_t)((h >> 32) & 1);
        if (h & 1) {
            pruned_ccapsule(pc, a0, ty, cellz + other,
                            a1, ty, cellz + other, tr,
                            x0, x1, y0, y1, z0, z1);
        } else {
            pruned_ccapsule(pc, cellx + other, ty, a0,
                            cellx + other, ty, a1, tr,
                            x0, x1, y0, y1, z0, z1);
        }
    }
}

__attribute__((noinline))
static void pruned_gather_cell(uint64_t seed, int64_t ix, int64_t iz,
                                      uint32_t preset,
                                      int64_t x0, int64_t x1, int64_t y0,
                                      int64_t y1, int64_t z0, int64_t z1,
                                      PrunedChunk& pc) {
    if (preset == PRUNED_LATTICE)
        lattice_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, pc);
    else if (preset == PRUNED_ROOTS)
        roots_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, pc);
    else if (preset == PRUNED_CORAL)
        coral_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, pc);
    else
        ruins_gather_cell(seed, ix, iz, x0, x1, y0, y1, z0, z1, pc);
    pruned_gather_erosion(seed, ix, iz, preset, x0, x1, y0, y1, z0, z1, pc);
}

// --- infinite upward high-altitude scaffold --------------------------------
// Every chunk owns a vertical spine rooted in the ground and continuing
// upward without a ceiling.  Above PRUNED_SKY_START each vertical chunk adds
// hashed branches attached to that spine, all strictly inside local 1..14 so
// independently streamed chunks seam.  Cut islands are still placed by
// pruned_gather_islands(); BFS deletes them at every altitude.
__attribute__((noinline))
static void pruned_gather_high(uint64_t seed, int64_t cx, int64_t cy,
                               int64_t cz, uint32_t preset,
                               PrunedChunk& pc) {
    const int32_t x0 = (int32_t)(cx * 16);
    const int32_t y0 = (int32_t)(cy * 16);
    const int32_t z0 = (int32_t)(cz * 16);
    const int64_t xb0 = x0, xb1 = x0 + 15;
    const int64_t yb0 = y0, yb1 = y0 + 15;
    const int64_t zb0 = z0, zb1 = z0 + 15;
    const int32_t sx = pc.trunk_x - x0;
    const int32_t sz = pc.trunk_z - z0;
    const uint64_t salt = SALT_PR_HIGH + (uint64_t)preset * 0x40ull;
    int32_t ex[3], ey[3], ez[3];

    for (int slot = 0; slot < 3; ++slot) {
        const uint64_t h = hash_cell(seed, cx, cy, cz,
                                     salt + (uint64_t)slot);
        const int32_t ay = 3 + (int32_t)((h >> 0) % 10);
        ex[slot] = 3 + (int32_t)((h >> 8) % 10);
        ey[slot] = 3 + (int32_t)((h >> 16) % 10);
        ez[slot] = 3 + (int32_t)((h >> 24) % 10);
        const int32_t r = (preset == PRUNED_CORAL) ? 2 : 1;
        pruned_capsule(pc,
                       pc.trunk_x, y0 + ay, pc.trunk_z,
                       x0 + ex[slot], y0 + ey[slot], z0 + ez[slot], r,
                       xb0, xb1, yb0, yb1, zb0, zb1);
        const int32_t sr = (preset == PRUNED_CORAL) ? 2 :
                           (preset == PRUNED_LATTICE) ? 2 : 1;
        pruned_sphere(pc, x0 + ex[slot], y0 + ey[slot], z0 + ez[slot],
                      sr, xb0, xb1, yb0, yb1, zb0, zb1);
    }
    // Bridge two branch tips; both are already attached to the spine.
    pruned_capsule(pc,
                   x0 + ex[0], y0 + ey[0], z0 + ez[0],
                   x0 + ex[1], y0 + ey[1], z0 + ez[1], 1,
                   xb0, xb1, yb0, yb1, zb0, zb1);

    if (preset == PRUNED_RUINS) {
        const uint64_t h = hash_cell(seed, cx, cy, cz, salt + 8ull);
        const int32_t w = 1 + (int32_t)((h >> 0) & 1);
        int32_t lx0 = sx < ex[2] ? sx : ex[2];
        int32_t lx1 = sx > ex[2] ? sx : ex[2];
        int32_t lz0 = sz - w;
        int32_t lz1 = sz + w;
        if (lx0 < 1) lx0 = 1;
        if (lx1 > 14) lx1 = 14;
        if (lz0 < 1) lz0 = 1;
        if (lz1 > 14) lz1 = 14;
        const int32_t ly0 = 3 + (int32_t)((h >> 8) % 4);
        const int32_t ly1 = 8 + (int32_t)((h >> 12) % 5);
        pruned_box(pc, x0 + lx0, y0 + ly0, z0 + lz0,
                   x0 + lx1, y0 + ly1, z0 + lz1,
                   xb0, xb1, yb0, yb1, zb0, zb1);
        pruned_capsule(pc,
                       x0 + lx0, y0 + ly1, z0 + sz,
                       x0 + lx1, y0 + ly1, z0 + sz, 1,
                       xb0, xb1, yb0, yb1, zb0, zb1);
    }

    // A carve pocket offset away from the trunk; it never severs the trunk.
    const uint64_t hc = hash_cell(seed, cx, cy, cz, salt + 16ull);
    const int32_t px = sx + (sx <= 7 ? 4 : -4);
    const int32_t pz = sz + (sz <= 7 ? 4 : -4);
    const int32_t py = 3 + (int32_t)((hc >> 0) % 10);
    const int32_t pr = 1 + (int32_t)((hc >> 8) & 1);
    pruned_csphere(pc, x0 + px, y0 + py, z0 + pz, pr,
                   xb0, xb1, yb0, yb1, zb0, zb1);
}

// --- per-chunk detachable islands (strictly local 1..14) -------------------
// Candidate islands are placed inside a chunk's interior and connected to the
// vertical spine by a thin tether, so the candidate scaffold is connected by
// construction.  A hash-selected subset is then carved with a one-voxel
// erosion moat around the island; the moat severs the tether and the island
// becomes a detached piece that the LNH BFS pass deletes.  Uncarved islands
// stay attached to the spine and survive.

__attribute__((noinline))
static void pruned_add_island_sphere(PrunedChunk& pc, uint64_t seed,
                                     int64_t cx, int64_t cy, int64_t cz,
                                     int32_t slot, int32_t r,
                                     int32_t cut_pct,
                                     int32_t slx, int32_t slz) {
    if (pc.nisph >= PRUNED_MAX_ISPH) return;
    const uint64_t h = hash_cell(seed, cx, cy, cz,
                                 SALT_PR_ISLAND + (uint64_t)slot);
    const int32_t lo = r + 2;
    const int32_t span = 12 - 2 * r;      // r=2 -> 8, r=5 -> 2
    if (span <= 0) return;
    const int32_t lx = lo + (int32_t)((h >> 0) % (uint64_t)span);
    const int32_t ly = lo + (int32_t)((h >> 4) % (uint64_t)span);
    const int32_t lz = lo + (int32_t)((h >> 8) % (uint64_t)span);
    const int32_t wy = (int32_t)(cy * 16) + ly;
    if (wy < 0) return;
    const int32_t wx = (int32_t)(cx * 16) + lx;
    const int32_t wz = (int32_t)(cz * 16) + lz;
    const int32_t sx = (int32_t)(cx * 16) + slx;
    const int32_t sz = (int32_t)(cz * 16) + slz;
    PrunedIslandSph& isl = pc.isph[pc.nisph++];
    isl.s.x = wx; isl.s.y = wy; isl.s.z = wz; isl.s.r = r;
    isl.cut = (((h >> 12) % 100) < (uint64_t)cut_pct) ? 1 : 0;
    pruned_capsule(pc, wx, wy, wz, sx, wy, sz, 1,
                   (int64_t)(cx * 16), (int64_t)(cx * 16) + 15,
                   (int64_t)(cy * 16), (int64_t)(cy * 16) + 15,
                   (int64_t)(cz * 16), (int64_t)(cz * 16) + 15);
}

__attribute__((noinline))
static void pruned_gather_islands(uint64_t seed, int64_t cx, int64_t cy,
                                  int64_t cz, uint32_t preset, bool high,
                                  PrunedChunk& pc) {
    const int32_t slx = (high ? pc.trunk_x : pc.spine_x) -
                        (int32_t)(cx * 16);
    const int32_t slz = (high ? pc.trunk_z : pc.spine_z) -
                        (int32_t)(cz * 16);
    for (int slot = 0; slot < 3; ++slot) {
        const uint64_t h = hash_cell(seed, cx, cy, cz,
                                     SALT_PR_ISLAND + (uint64_t)slot);
        int32_t r = 3;
        int32_t cut = slot == 2 ? 70 : 85;
        if (preset == PRUNED_LATTICE) {
            if (slot == 0) r = 3 + (int32_t)((h >> 32) % 3);
            else if (slot == 1) r = 2 + (int32_t)((h >> 32) & 1);
        } else if (preset == PRUNED_ROOTS) {
            if (slot == 0) r = 3 + (int32_t)((h >> 32) & 1);
        } else if (preset == PRUNED_CORAL) {
            if (slot == 0) r = 3 + (int32_t)((h >> 32) & 1);
            else if (slot == 1) r = 2 + (int32_t)((h >> 32) & 1);
        } else {
            if (slot == 0) r = 4;
            else if (slot == 1) r = 3;
        }
        pruned_add_island_sphere(pc, seed, cx, cy, cz, slot, r, cut,
                                 slx, slz);
    }
}

// --- per-voxel evaluation --------------------------------------------------
__attribute__((noinline))
static void pruned_eval(int64_t wx, int64_t wy, int64_t wz,
                               int32_t ground_h, uint32_t preset,
                               const PrunedChunk& pc,
                               bool& base_hit, bool& top_hit,
                               bool& carve_hit, bool& detail_hit,
                               uint8_t& base_mat) {
    base_mat = MAT_STONE;
    const bool ground = (wy >= 0 && wy <= ground_h);
    const int64_t tdx = wx - pc.trunk_x;
    const int64_t tdz = wz - pc.trunk_z;
    const bool on_trunk = wy >= 0 &&
        tdx * tdx + tdz * tdz <= (int64_t)pc.trunk_r * pc.trunk_r;

    bool feat = false;
    for (int i = 0; i < pc.ncap && !feat; ++i)
        if (capsule_hit(pc.caps[i], wx, wy, wz)) feat = true;
    for (int i = 0; i < pc.nsph && !feat; ++i)
        if (sphere_hit(pc.sphs[i], wx, wy, wz)) feat = true;
    for (int i = 0; i < pc.nbox && !feat; ++i)
        if (pbox_hit(pc.boxes[i], wx, wy, wz)) feat = true;
    for (int i = 0; i < pc.nisph && !feat; ++i)
        if (sphere_hit(pc.isph[i].s, wx, wy, wz)) feat = true;
    if (!feat && wy >= 0 && wy <= pc.spine_top) {
        const int64_t sdx = wx - pc.spine_x;
        const int64_t sdz = wz - pc.spine_z;
        if (sdx * sdx + sdz * sdz <= (int64_t)pc.spine_r * pc.spine_r)
            feat = true;
    }
    if (!feat && on_trunk) feat = true;

    bool carve = false;
    for (int i = 0; i < pc.nccap && !carve; ++i)
        if (capsule_hit(pc.ccaps[i], wx, wy, wz)) carve = true;
    for (int i = 0; i < pc.ncsph && !carve; ++i)
        if (sphere_hit(pc.csphs[i], wx, wy, wz)) carve = true;

    // Erosion moats around cut islands: one-voxel shell outside the solid.
    for (int i = 0; i < pc.nisph && !carve; ++i) {
        const PrunedIslandSph& isl = pc.isph[i];
        if (!isl.cut) continue;
        const int64_t dx = wx - isl.s.x;
        const int64_t dy = wy - isl.s.y;
        const int64_t dz = wz - isl.s.z;
        const int64_t r = isl.s.r;
        const int64_t d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > r * r && d2 <= (r + 1) * (r + 1)) carve = true;
    }
    // The trunk is the permanent ground connection for the infinite
    // high-altitude scaffold; erosion must never sever it.  The legacy
    // surface spine remains carveable as before.
    if (on_trunk) carve = false;
    base_hit = ground || feat;
    if (feat) base_mat = pruned_solid_mat(preset);
    top_hit = ground && (wy == ground_h);
    carve_hit = carve;
    detail_hit = (wy >= 0 && wy == ground_h + 1) &&
                 (((wx + 2 * wz + pc.moss_phase) & 7) == 0);
}

__attribute__((noinline))
static uint32_t emit_pruned_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t preset,
                                  uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    if (preset >= PRUNED_PRESET_COUNT) preset = PRUNED_LATTICE;
    const int64_t x0 = cx * 16, x1 = x0 + 15;
    const int64_t y0 = cy * 16, y1 = y0 + 15;
    const int64_t z0 = cz * 16, z1 = z0 + 15;
    // Ground is y=0..2; surface features reach ~55, and the vertical spine
    // plus hashed high-altitude branches continue upward without a ceiling.
    if (y1 < 0) return 0;

    PrunedChunk pc;
    pc.ncap = pc.nsph = pc.nbox = 0;
    pc.nccap = pc.ncsph = 0;
    pc.nisph = 0;
    pc.moss_phase = (int32_t)(seed & 15);

    {
        const uint64_t hs = hash_cell(seed, cx, 0, cz, SALT_PR_SPINE);
        const int32_t slx = 4 + (int32_t)((hs >> 0) % 8);   // 4..11
        const int32_t slz = 4 + (int32_t)((hs >> 8) % 8);
        pc.spine_x = (int32_t)(cx * 16) + slx;
        pc.spine_z = (int32_t)(cz * 16) + slz;
        pc.spine_r = 1 + (int32_t)((hs >> 16) & 1);         // 1..2
        pc.spine_top = 48 + (int32_t)((hs >> 20) % 16);     // 48..63

        // Separate narrow trunk from ground to arbitrarily high altitude.
        // It is placed away from the legacy spine and protected from carving.
        const int32_t tlx = (slx <= 7) ? 12 : 3;
        const int32_t tlz = (slz <= 7) ? 12 : 3;
        pc.trunk_x = (int32_t)(cx * 16) + tlx;
        pc.trunk_z = (int32_t)(cz * 16) + tlz;
        pc.trunk_r = 1;
    }

    if (y0 < PRUNED_SKY_START) {
        const int64_t ix_min = floor_div(x0 - PRUNED_MARGIN, PRUNED_CELL);
        const int64_t ix_max = floor_div(x1 + PRUNED_MARGIN, PRUNED_CELL);
        const int64_t iz_min = floor_div(z0 - PRUNED_MARGIN, PRUNED_CELL);
        const int64_t iz_max = floor_div(z1 + PRUNED_MARGIN, PRUNED_CELL);
        for (int64_t ix = ix_min; ix <= ix_max; ++ix)
            for (int64_t iz = iz_min; iz <= iz_max; ++iz)
                pruned_gather_cell(seed, ix, iz, preset,
                                   x0, x1, y0, y1, z0, z1, pc);
    } else {
        pruned_gather_high(seed, cx, cy, cz, preset, pc);
    }

    pruned_gather_islands(seed, cx, cy, cz, preset,
                          y0 >= PRUNED_SKY_START, pc);

    int8_t ground_h[256];
    const uint64_t gsalt = pruned_ground_salt(preset);
    if (y1 >= 0 && y0 <= 2) {
        for (int lx = 0; lx < 16; ++lx)
            for (int lz = 0; lz < 16; ++lz)
                ground_h[lx * 16 + lz] = (int8_t)pruned_ground_h(
                    x0 + lx, z0 + lz, seed, gsalt);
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
                pruned_eval(wx, wy, wz, ground_h[lx * 16 + lz], preset, pc,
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

}  // namespace layers

#endif
