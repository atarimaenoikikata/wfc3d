#ifndef WFC3D_PERC_HXX_
#define WFC3D_PERC_HXX_

// ---------------------------------------------------------------------------
// C: percolation / connected-component cave terrain (Morton-format mode
// "percolation").  Deterministic per region with a halo for seam continuity.
//
// Contract with sw_kernel_main.cpp:
//   bool perc::generate_chunk(cx, cy, cz, seed, preset, solidity_q,
//                             out[layers::NV], stats[4]);
//
// * out is the 16^3 material array in renderer order
//   out[(lx << 8) | (ly << 4) | lz].
// * Return false on a hard failure; true on success.
// * stats[0..2] are free-form counters echoed to the host; stats[3] reserved.
// * Output voxel layer lives in structure 6 (layers::S_FINAL), scratch in
//   2..5/7.  The host clears structures 2..7 (layer_clear(0)) on world reset.
//
// Algorithm (integer-only, LNH graph BFS):
//   * Coarse graph cells are 4^3 voxels.  A region is 2x2x2 chunks = 8^3
//     cells, extended by a one-cell halo to 10^3 cells.  Every chunk in a
//     region rebuilds the same deterministic region graph, so chunks within a
//     region share bit-identical geometry.
//   * Site percolation: hash3(seed, preset, world cell coords) decides whether
//     a cell is open; open cells are stored in S_OPEN (struct 2, insert-built
//     so SEARCH is reliable).
//   * Preset 1 ("channels") additionally uses edge percolation: traversable
//     edges are hashed from the lower cell + axis.
//   * Level-synchronous BFS over the 6-connected open graph, seeded from all
//     open cells on the halo shell.  Frontier levels live in the SCRATCH
//     structure (struct 7, alternating with struct 4 as the next level);
//     visited cells are stored in S_VISITED (struct 3) with their BFS
//     distance in the value field.  Membership tests use SEARCH.
//   * Output: solid rock everywhere except spheres carved around visited
//     cells.  Caverns widen the carve radius with BFS distance (blobby
//     connected chambers); channels keep a narrow radius.  Materials are
//     assigned from strata/chalk, grass, moss and bark.
//   * The requested chunk's solid voxels are emitted as sparse Morton keys
//     into S_OUT (struct 6) after clearing it; scratch structures are cleared
//     per request too, so memory stays bounded.
// ---------------------------------------------------------------------------

#include "morton.hxx"

namespace perc {

static const uint64_t S_OPEN = 2;                   // open percolation sites
static const uint64_t S_VISITED = 3;                // BFS visited cells (+dist)
static const uint64_t S_NEXT = 4;                   // next BFS level frontier
static const uint64_t S_OUT = layers::S_FINAL;      // 6: output voxel layer
static const uint64_t S_FRONTIER = layers::S_SCRATCH; // 7: current frontier

static const uint32_t N_PRESETS = 2;    // caverns, channels

// Graph geometry: 4 voxels per cell, 4 cells per chunk, 2 chunks per region
// axis (8 cells), plus a one-cell halo on every side (10 cells).
static const int64_t CELL_VOX = 4;
static const int64_t CELLS_PER_CHUNK = 4;
static const int64_t REGION_CHUNKS = 2;
static const int64_t REGION_CELLS = CELLS_PER_CHUNK * REGION_CHUNKS; // 8
static const int64_t EXT_CELLS = REGION_CELLS + 2;                   // 10

static const int64_t CELL_BIAS = 1ll << 19;  // 20-bit biased cell coords
static const uint128_t CELL_STEP_X = (uint128_t)1;
static const uint128_t CELL_STEP_Y = (uint128_t)1 << 20;
static const uint128_t CELL_STEP_Z = (uint128_t)1 << 40;

static const uint64_t SALT_SITE = 0x5045524353495445ull;  // "PERCSITE"
static const uint64_t SALT_EDGE = 0x5045524345444745ull;  // "PERCEDGE"
static const uint64_t SALT_MAT  = 0x504552434d415431ull;  // "PERCMAT1"

static inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b) < 0) --q;
    return q;
}

static inline uint128_t cell_key(int64_t gx, int64_t gy, int64_t gz) {
    const uint64_t ux = (uint64_t)(gx + CELL_BIAS) & 0xFFFFFull;
    const uint64_t uy = (uint64_t)(gy + CELL_BIAS) & 0xFFFFFull;
    const uint64_t uz = (uint64_t)(gz + CELL_BIAS) & 0xFFFFFull;
    return (uint128_t)ux | ((uint128_t)uy << 20) | ((uint128_t)uz << 40);
}

static inline void decode_cell(uint128_t k, int64_t &gx, int64_t &gy,
                               int64_t &gz) {
    gx = (int64_t)((uint64_t)k & 0xFFFFFull) - CELL_BIAS;
    gy = (int64_t)(((uint64_t)k >> 20) & 0xFFFFFull) - CELL_BIAS;
    gz = (int64_t)(((uint64_t)k >> 40) & 0xFFFFFull) - CELL_BIAS;
}

// --- deterministic percolation decisions -----------------------------------
static inline bool site_open(int64_t gx, int64_t gy, int64_t gz,
                             uint64_t seed, uint32_t preset, int64_t sq) {
    const uint64_t salt =
        SALT_SITE ^ ((uint64_t)preset * 0xBF58476D1CE4E5B9ull);
    const int h = (int)morton::hbyte(gx, gy, gz, seed, salt);
    int thr;
    if (preset == 0) {                       // caverns: site percolation
        thr = 118 - (int)((sq - 300) / 6);
    } else {                                 // channels: sparser open sites
        thr = 190 - (int)((sq - 300) / 5);
    }
    if (thr < 8) thr = 8;
    if (thr > 240) thr = 240;
    return h < thr;
}

// Edge between the current cell and its neighbour in direction d
// (0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z).  Keyed by the lower cell + axis.
static inline bool edge_open(int64_t gx, int64_t gy, int64_t gz, int d,
                             uint64_t seed, int64_t sq) {
    int64_t ex = gx, ey = gy, ez = gz;
    uint64_t axis;
    if (d == 0) {
        axis = 0;
    } else if (d == 1) {
        axis = 0;
        ex = gx - 1;
    } else if (d == 2) {
        axis = 1;
    } else if (d == 3) {
        axis = 1;
        ey = gy - 1;
    } else if (d == 4) {
        axis = 2;
    } else {
        axis = 2;
        ez = gz - 1;
    }
    int thr = 110 - (int)((sq - 300) / 8);
    if (thr < 8) thr = 8;
    if (thr > 230) thr = 230;
    const uint64_t salt =
        SALT_EDGE ^ (axis * 0x9E3779B97F4A7C15ull);
    return (int)morton::hbyte(ex, ey, ez, seed, salt) < thr;
}

static inline uint32_t cell_radius(uint32_t preset, uint32_t dist) {
    if (preset == 1) return 2;               // channels: narrow 2x2 tunnels
    if (dist >= 4) return 4;                 // caverns: widen with BFS dist
    if (dist >= 2) return 3;
    return 2;
}

static inline uint8_t pick_material(int64_t wx, int64_t wy, int64_t wz,
                                    uint64_t seed, uint32_t preset,
                                    bool air_adj, bool air_up) {
    if (!air_adj) return morton::strata(wx, wy, wz, seed);
    const uint64_t h = morton::hash3(wx, wy, wz, seed, SALT_MAT);
    const uint32_t r = (uint32_t)((h >> 32) & 255ull);
    if (air_up) {
        if (preset == 0 && r < 160) return layers::MAT_GRASS;
        if (r < 100) return layers::MAT_MOSS;
    }
    if (preset == 1 && r < 80) return layers::MAT_BARK;
    if (r < 128) return layers::MAT_MOSS;
    return morton::strata(wx, wy, wz, seed);
}

static inline bool generate_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t preset, int64_t sq,
                                  uint8_t out[layers::NV],
                                  uint32_t stats[4]) {
    stats[0] = stats[1] = stats[2] = stats[3] = 0;
    if (preset >= N_PRESETS) {
        memset(out, 0, layers::NV);
        return false;
    }

    // Reset our scratch structures and the output layer for this request.
    lnh_del_str_sync(S_OPEN);
    lnh_del_str_sync(S_VISITED);
    lnh_del_str_sync(S_NEXT);
    lnh_del_str_sync(S_FRONTIER);
    lnh_del_str_sync(5);
    lnh_del_str_sync(S_OUT);

    // --- region coordinates (with one-cell halo) ---------------------------
    const int64_t rx = floor_div(cx, REGION_CHUNKS);
    const int64_t ry = floor_div(cy, REGION_CHUNKS);
    const int64_t rz = floor_div(cz, REGION_CHUNKS);
    const int64_t gx0 = rx * REGION_CELLS - 1;
    const int64_t gy0 = ry * REGION_CELLS - 1;
    const int64_t gz0 = rz * REGION_CELLS - 1;

    // --- 1. build the open site set in S_OPEN ------------------------------
    uint32_t open_count = 0;
    for (int64_t ix = 0; ix < EXT_CELLS; ++ix) {
        const int64_t gx = gx0 + ix;
        for (int64_t iy = 0; iy < EXT_CELLS; ++iy) {
            const int64_t gy = gy0 + iy;
            for (int64_t iz = 0; iz < EXT_CELLS; ++iz) {
                const int64_t gz = gz0 + iz;
                if (!site_open(gx, gy, gz, seed, preset, sq)) continue;
                if (!lnh_ins_async(S_OPEN, cell_key(gx, gy, gz), 1)) {
                    lnh_sync();
                    return false;
                }
                ++open_count;
            }
        }
    }
    lnh_sync();

    // --- 2. seed the BFS from open cells on the halo shell -----------------
    uint32_t visited_count = 0;
    for (int64_t ix = 0; ix < EXT_CELLS; ++ix) {
        const int64_t gx = gx0 + ix;
        for (int64_t iy = 0; iy < EXT_CELLS; ++iy) {
            const int64_t gy = gy0 + iy;
            for (int64_t iz = 0; iz < EXT_CELLS; ++iz) {
                if (ix != 0 && ix != EXT_CELLS - 1 &&
                    iy != 0 && iy != EXT_CELLS - 1 &&
                    iz != 0 && iz != EXT_CELLS - 1) continue;
                const int64_t gz = gz0 + iz;
                if (!site_open(gx, gy, gz, seed, preset, sq)) continue;
                const uint128_t k = cell_key(gx, gy, gz);
                if (!lnh_ins_sync(S_VISITED, k, 0)) return false;
                if (!lnh_ins_sync(S_FRONTIER, k, 0)) return false;
                ++visited_count;
            }
        }
    }

    // --- 3. level-synchronous BFS over the open graph ----------------------
    uint32_t searches = 0;
    uint32_t level = 0;
    uint64_t cur = S_FRONTIER;
    uint64_t nxt = S_NEXT;
    while (lnh_get_first(cur)) {
        for (;;) {
            if (!lnh_get_first(cur)) break;
            uint128_t keys[16];
            uint32_t n = 0;
            uint128_t k = lnh_core.result.key;
            for (;;) {
                keys[n++] = k;
                if (n >= 16) break;
                if (!lnh_next(cur, k)) break;
                k = lnh_core.result.key;
            }
            for (uint32_t i = 0; i < n; ++i) lnh_del_sync(cur, keys[i]);
            for (uint32_t i = 0; i < n; ++i) {
                int64_t gx, gy, gz;
                decode_cell(keys[i], gx, gy, gz);
                for (int d = 0; d < 6; ++d) {
                    uint128_t nk;
                    if (d == 0) nk = keys[i] + CELL_STEP_X;
                    else if (d == 1) nk = keys[i] - CELL_STEP_X;
                    else if (d == 2) nk = keys[i] + CELL_STEP_Y;
                    else if (d == 3) nk = keys[i] - CELL_STEP_Y;
                    else if (d == 4) nk = keys[i] + CELL_STEP_Z;
                    else nk = keys[i] - CELL_STEP_Z;
                    ++searches;
                    if (!lnh_search(S_OPEN, nk)) continue;
                    if (preset == 1 &&
                        !edge_open(gx, gy, gz, d, seed, sq)) continue;
                    if (lnh_search(S_VISITED, nk)) continue;
                    if (!lnh_ins_sync(S_VISITED, nk, level + 1)) return false;
                    if (!lnh_ins_sync(nxt, nk, level + 1)) return false;
                    ++visited_count;
                }
            }
        }
        const uint64_t tmp = cur;
        cur = nxt;
        nxt = tmp;
        ++level;
    }

    // --- 4. carve the requested chunk from visited cells -------------------
    memset(out, 1, layers::NV);  // solid rock marker; carved to 0 below
    const int64_t X0 = cx * 16, Y0 = cy * 16, Z0 = cz * 16;
    const int64_t subx = cx - rx * REGION_CHUNKS;
    const int64_t suby = cy - ry * REGION_CHUNKS;
    const int64_t subz = cz - rz * REGION_CHUNKS;
    const int64_t bx = subx * CELLS_PER_CHUNK + 1;  // first chunk cell index
    const int64_t by = suby * CELLS_PER_CHUNK + 1;
    const int64_t bz = subz * CELLS_PER_CHUNK + 1;
    // One cell of margin around the chunk, clipped to the extended grid.
    const int64_t ix_lo = bx > 0 ? bx - 1 : 0;
    const int64_t ix_hi = bx + CELLS_PER_CHUNK < EXT_CELLS
                              ? bx + CELLS_PER_CHUNK : EXT_CELLS - 1;
    const int64_t iy_lo = by > 0 ? by - 1 : 0;
    const int64_t iy_hi = by + CELLS_PER_CHUNK < EXT_CELLS
                              ? by + CELLS_PER_CHUNK : EXT_CELLS - 1;
    const int64_t iz_lo = bz > 0 ? bz - 1 : 0;
    const int64_t iz_hi = bz + CELLS_PER_CHUNK < EXT_CELLS
                              ? bz + CELLS_PER_CHUNK : EXT_CELLS - 1;

    for (int64_t ix = ix_lo; ix <= ix_hi; ++ix) {
        const int64_t gx = gx0 + ix;
        for (int64_t iy = iy_lo; iy <= iy_hi; ++iy) {
            const int64_t gy = gy0 + iy;
            for (int64_t iz = iz_lo; iz <= iz_hi; ++iz) {
                const int64_t gz = gz0 + iz;
                if (!lnh_search(S_VISITED, cell_key(gx, gy, gz))) continue;
                const uint32_t dist = (uint32_t)lnh_core.result.value;
                const int64_t r = (int64_t)cell_radius(preset, dist);
                const int64_t spill = r > 2 ? r - 2 : 0;
                const int64_t wx_lo = gx * CELL_VOX - spill;
                const int64_t wx_hi = gx * CELL_VOX + 3 + spill;
                const int64_t wy_lo = gy * CELL_VOX - spill;
                const int64_t wy_hi = gy * CELL_VOX + 3 + spill;
                const int64_t wz_lo = gz * CELL_VOX - spill;
                const int64_t wz_hi = gz * CELL_VOX + 3 + spill;
                const int64_t lx0 = wx_lo > X0 ? wx_lo - X0 : 0;
                const int64_t lx1 = wx_hi < X0 + 15 ? wx_hi - X0 : 15;
                const int64_t ly0 = wy_lo > Y0 ? wy_lo - Y0 : 0;
                const int64_t ly1 = wy_hi < Y0 + 15 ? wy_hi - Y0 : 15;
                const int64_t lz0 = wz_lo > Z0 ? wz_lo - Z0 : 0;
                const int64_t lz1 = wz_hi < Z0 + 15 ? wz_hi - Z0 : 15;
                if (lx0 > lx1 || ly0 > ly1 || lz0 > lz1) continue;
                const int64_t rr = 4 * r * r;  // doubled-coordinate radius^2
                for (int64_t lx = lx0; lx <= lx1; ++lx) {
                    const int64_t dx2 = 2 * ((X0 + lx) - gx * CELL_VOX) - 3;
                    for (int64_t ly = ly0; ly <= ly1; ++ly) {
                        const int64_t dy2 = 2 * ((Y0 + ly) - gy * CELL_VOX) - 3;
                        for (int64_t lz = lz0; lz <= lz1; ++lz) {
                            const int64_t dz2 =
                                2 * ((Z0 + lz) - gz * CELL_VOX) - 3;
                            if (dx2 * dx2 + dy2 * dy2 + dz2 * dz2 > rr)
                                continue;
                            out[((uint32_t)lx << 8) | ((uint32_t)ly << 4) |
                                (uint32_t)lz] = 0;
                        }
                    }
                }
            }
        }
    }

    // --- 5. assign rock/wall materials -------------------------------------
    for (int lx = 0; lx < 16; ++lx) {
        for (int ly = 0; ly < 16; ++ly) {
            for (int lz = 0; lz < 16; ++lz) {
                const uint32_t idx =
                    ((uint32_t)lx << 8) | ((uint32_t)ly << 4) | (uint32_t)lz;
                if (out[idx] == 0) continue;
                bool air_adj = false, air_up = false;
                if (lx > 0 && out[idx - 256] == 0) air_adj = true;
                if (lx < 15 && out[idx + 256] == 0) air_adj = true;
                if (lz > 0 && out[idx - 1] == 0) air_adj = true;
                if (lz < 15 && out[idx + 1] == 0) air_adj = true;
                if (ly > 0 && out[idx - 16] == 0) air_adj = true;
                if (ly < 15 && out[idx + 16] == 0) {
                    air_adj = true;
                    air_up = true;
                }
                out[idx] = pick_material(
                    X0 + lx, Y0 + ly, Z0 + lz, seed, preset, air_adj, air_up);
            }
        }
    }

    // --- 6. emit the requested chunk as sparse Morton voxels into S_OUT ----
    const uint64_t base = morton::chunk_base(cx, cy, cz);
    uint32_t emitted = 0;
    for (int lx = 0; lx < 16; ++lx) {
        for (int ly = 0; ly < 16; ++ly) {
            for (int lz = 0; lz < 16; ++lz) {
                const uint8_t mat =
                    out[((uint32_t)lx << 8) | ((uint32_t)ly << 4) |
                        (uint32_t)lz];
                if (!mat) continue;
                const uint64_t key =
                    base | morton::interleave12((uint32_t)lx, (uint32_t)ly,
                                                (uint32_t)lz);
                if (!lnh_ins_async(S_OUT, key, mat)) {
                    lnh_sync();
                    return false;
                }
                ++emitted;
            }
        }
    }
    lnh_sync();

    stats[0] = open_count;
    stats[1] = visited_count;
    stats[2] = searches;
    stats[3] = 0;
    return true;
}

}  // namespace perc

#endif
