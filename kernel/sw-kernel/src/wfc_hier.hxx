#ifndef WFC3D_WFC_HIER_HXX_
#define WFC3D_WFC_HIER_HXX_

// ---------------------------------------------------------------------------
// Hierarchical WFC: a 4x4x4 lattice of 4x4x4-voxel macro cells constrains the
// usual 8x8x8 fine-cell WFC solver.  Bit-exact mirror of wfc3d/hierarchical.py.
//
// * Macro cells: 64 per chunk, tile = 64-bit occupancy pattern of a 4x4x4
//   block, 16-bit face sockets (four 4-bit fine quadrants).
// * Fine cells: 512 per chunk, the existing 2x2x2 tiles (wfc.hxx).
// * LNH structure 1 holds both layers: fine keys are 60-bit Morton voxel keys
//   of the cell's minimum voxel (2*wx, 2*wy, 2*wz); macro keys are Morton
//   keys of (4*mx, 4*my, 4*mz) with bit 60 set to keep the two disjoint.
// * Macro tables (face sockets, sub-block buckets, priors, allowed mask) are
//   host-precomputed and uploaded once by init_macro_tileset.  Compat masks
//   are derived from the face table on the fly, and the fine per-cell macro
//   constraints are provided by callbacks instead of a 4 KB mask array, to
//   keep the `full` kernel image inside its 64 KB RAM budget.
// * The macro solver mirrors generate_chunk_macro / run_macro (same 64-bit
//   LCG, MRV tie-break, macro priors, seam tolerance ladder).  The fine solver
//   reuses wfc::run_wfc with the per-cell macro mask / bucket hooks.
// ---------------------------------------------------------------------------

#include <string.h>
#include "lnh64.h"
#include "lnh64.hxx"
#include "common.hxx"
#include "wfc.hxx"

namespace wfc_hier {

static const int MACRO_CH = 4;                 // macro cells per chunk side
static const int MNC = MACRO_CH * MACRO_CH * MACRO_CH;  // 64
static const int MACRO_MAX_TOL = 16;           // 16-bit sockets: 16 = ignore
static const int MACRO_LADDER[4] = {-1, 4, 8, 16};
static const int FINE_LADDER[3] = {-1, 2, 4};

static const uint64_t ATTEMPT_STRIDE = 0x9E3779B97F4A7C15ull;
static const uint64_t MACRO_SEED_SALT = 0xD1B54A32D192ED03ull;
static const uint64_t FINE_SEED_SALT = 0x94D049BB133111EBull;

// Direction order matches wfc.hxx / tileset.py: PX, NX, PY, NY, PZ, NZ.
static const int PX = 0, NX = 1, PY = 2, NY = 3, PZ = 4, NZ = 5;

// --- host-uploaded macro tileset -----------------------------------------
static uint16_t macro_face[6][wfc::MAX_TILES];     // 16-bit macro face socket
static uint32_t macro_sub_buckets[wfc::MAX_TILES]; // 8 packed 4-bit buckets
static uint16_t macro_prior[wfc::MAX_BUCKETS][wfc::MAX_TILES]; // <=65535
static uint32_t macro_n_tiles = 0;
static uint32_t macro_n_buckets = 1;
static uint64_t macro_tile_mask = 0;   // (1 << n_macro) - 1
static uint64_t macro_full_mask = 0;   // allowed_mask & macro_tile_mask

// Current fine-chunk macro solution (only 64 bytes; fine cell constraints are
// computed on demand from this + macro_face/macro_sub_buckets).
static uint8_t current_mtiles[MNC];

// --- macro cell key (bit 60 separates macro domains from fine keys) -------
static inline uint128_t macro_cell_key(int64_t mx, int64_t my, int64_t mz) {
    return static_cast<uint128_t>(
               wfc3d::morton_voxel_key(4 * mx, 4 * my, 4 * mz)) |
           (static_cast<uint128_t>(1) << 60);
}

static inline uint64_t macro_rng_next(uint64_t &state) {
    state = 6364136223846793005ull * state + 1442695040888963407ull;
    return state >> 17;
}

// compat[dir][t] = {u: macro_face[dir^1][u] == macro_face[dir][t]}.
static uint64_t macro_compat_mask(int dir, int t) {
    const uint16_t want = macro_face[dir][t];
    uint64_t m = 0;
    for (uint32_t u = 0; u < macro_n_tiles; ++u)
        if (macro_face[dir ^ 1][u] == want) m |= 1ull << u;
    return m;
}

static inline uint64_t macro_allowed(uint64_t d, int dir) {
    uint64_t m = 0;
    while (d) {
        const int t = __builtin_ctzll(d);
        d &= d - 1;
        m |= macro_compat_mask(dir, t);
    }
    return m;
}

static inline bool read_macro_domain(int64_t mx, int64_t my, int64_t mz,
                                     uint64_t &domain) {
    ++wfc::stat_lookups;
    if (!lnh_search(wfc::STRUCT, macro_cell_key(mx, my, mz))) return false;
    domain = lnh_core.result.value;
    return true;
}

// Mask of macro tiles compatible (<= tol differing socket bits) with ndom.
// Mirrors hierarchical._macro_seam_mask (tol >= 16 ignores the neighbour).
static uint64_t macro_seam_mask(int direction, uint64_t ndom, int tol) {
    if (tol >= MACRO_MAX_TOL) return macro_tile_mask;
    uint64_t m = 0;
    if (tol == 0) {
        while (ndom) {
            const int t = __builtin_ctzll(ndom);
            ndom &= ndom - 1;
            m |= macro_compat_mask(direction ^ 1, t);
        }
        return m;
    }
    while (ndom) {
        const int t = __builtin_ctzll(ndom);
        ndom &= ndom - 1;
        const uint16_t s = macro_face[direction ^ 1][t];
        for (uint32_t u = 0; u < macro_n_tiles; ++u) {
            const unsigned diff = (unsigned)(macro_face[direction][u] ^ s);
            if (__builtin_popcount(diff) <= tol) m |= 1ull << u;
        }
    }
    return m;
}

// Macro constraint propagation over the 64 cells (mirrors _macro_propagate).
static bool macro_propagate(uint64_t *dom, uint64_t dirty) {
    while (dirty) {
        uint64_t cur = dirty;
        dirty = 0;
        while (cur) {
            const int cell = __builtin_ctzll(cur);
            cur &= cur - 1;
            const uint64_t d = dom[cell];
            if (!d) return false;
            const int x = cell >> 4;
            const int y = (cell >> 2) & 3;
            const int z = cell & 3;
            for (int dir = 0; dir < 6; ++dir) {
                const int nx = x + wfc::DX[dir];
                const int ny = y + wfc::DY[dir];
                const int nz = z + wfc::DZ[dir];
                if (nx < 0 || nx >= MACRO_CH || ny < 0 || ny >= MACRO_CH ||
                    nz < 0 || nz >= MACRO_CH)
                    continue;
                const int n = (nx << 4) | (ny << 2) | nz;
                const uint64_t nd = dom[n] & macro_allowed(d, dir);
                ++wfc::stat_steps;
                if (nd != dom[n]) {
                    if (!nd) return false;
                    dom[n] = nd;
                    dirty |= 1ull << n;
                }
            }
        }
    }
    return true;
}

static int macro_pick(uint64_t &rng, uint64_t d, uint32_t bucket) {
    const uint16_t *w = macro_prior[bucket];
    uint64_t total = 0;
    for (uint64_t bits = d; bits; bits &= bits - 1)
        total += w[__builtin_ctzll(bits)];
    if (!total) return __builtin_ctzll(d);
    uint64_t r = macro_rng_next(rng) % total;
    for (uint64_t bits = d; bits; bits &= bits - 1) {
        const int t = __builtin_ctzll(bits);
        if (r < w[t]) return t;
        r -= w[t];
    }
    return __builtin_ctzll(d);
}

static inline uint8_t top_bit(uint64_t d) {
    return (uint8_t)(d ? 63 - __builtin_clzll(d) : 0);
}

// One macro-level attempt (mirrors hierarchical.generate_chunk_macro).
static bool macro_attempt(int64_t cx, int64_t cy, int64_t cz, uint64_t seed,
                          const uint8_t *buckets, int tolerance,
                          uint8_t *out_tiles, int &used_tol) {
    used_tol = 0;
    if (!macro_full_mask) return false;

    uint64_t dom[MNC];
    for (int i = 0; i < MNC; ++i) dom[i] = macro_full_mask;
    uint64_t rng = seed * 6364136223846793005ull + 1442695040888963407ull;
    const int64_t gx0 = cx * MACRO_CH;
    const int64_t gy0 = cy * MACRO_CH;
    const int64_t gz0 = cz * MACRO_CH;

    // 1) seam constraints from stored neighbouring macro chunks
    for (int cell = 0; cell < MNC; ++cell) {
        const int x = cell >> 4;
        const int y = (cell >> 2) & 3;
        const int z = cell & 3;
        if (x >= 1 && x <= MACRO_CH - 2 && y >= 1 && y <= MACRO_CH - 2 &&
            z >= 1 && z <= MACRO_CH - 2)
            continue;
        const int64_t wx = gx0 + x, wy = gy0 + y, wz = gz0 + z;
        int hit_dir[6];
        uint64_t hit_dom[6];
        int nhits = 0;
        for (int dir = 0; dir < 6; ++dir) {
            const int nx = x + wfc::DX[dir];
            const int ny = y + wfc::DY[dir];
            const int nz = z + wfc::DZ[dir];
            if (nx >= 0 && nx < MACRO_CH && ny >= 0 && ny < MACRO_CH &&
                nz >= 0 && nz < MACRO_CH)
                continue;
            uint64_t ndom = 0;
            if (read_macro_domain(wx + wfc::DX[dir], wy + wfc::DY[dir],
                                  wz + wfc::DZ[dir], ndom)) {
                hit_dir[nhits] = dir;
                hit_dom[nhits] = ndom;
                ++nhits;
            }
        }
        if (!nhits) continue;
        if (tolerance >= 0) {
            uint64_t d = macro_full_mask;
            for (int h = 0; h < nhits; ++h) {
                d &= macro_seam_mask(hit_dir[h], hit_dom[h], tolerance);
                if (!d) {
                    used_tol = tolerance;
                    return false;
                }
            }
            dom[cell] = d;
            if (tolerance > used_tol) used_tol = tolerance;
            continue;
        }
        uint64_t d = 0;
        for (int tol = 0; tol <= MACRO_MAX_TOL; ++tol) {
            d = macro_full_mask;
            for (int h = 0; h < nhits; ++h) {
                d &= macro_seam_mask(hit_dir[h], hit_dom[h], tol);
                if (!d) break;
            }
            if (d) {
                if (tol > used_tol) used_tol = tol;
                break;
            }
        }
        if (!d) {
            used_tol = MACRO_MAX_TOL;
            return false;
        }
        dom[cell] = d;
    }

    uint64_t dirty = 0;
    for (int i = 0; i < MNC; ++i)
        if (dom[i] != macro_full_mask) dirty |= 1ull << i;
    if (!macro_propagate(dom, dirty)) return false;

    // 2) MRV collapse with the same RNG / random tie-break as the CPU solver
    for (int iter = 0; iter < MNC; ++iter) {
        int best = -1;
        int best_pc = 65;
        uint64_t best_draw = 0;
        for (int i = 0; i < MNC; ++i) {
            const int pc = __builtin_popcountll(dom[i]);
            if (pc <= 1 || pc > best_pc) continue;
            const uint64_t draw = macro_rng_next(rng);
            if (pc < best_pc || draw < best_draw) {
                best = i;
                best_pc = pc;
                best_draw = draw;
            }
        }
        if (best < 0) {
            for (int i = 0; i < MNC; ++i) out_tiles[i] = top_bit(dom[i]);
            return true;
        }
        const int t = macro_pick(rng, dom[best], buckets[best]);
        dom[best] = 1ull << t;
        if (!macro_propagate(dom, 1ull << best)) return false;
    }
    for (int i = 0; i < MNC; ++i) out_tiles[i] = top_bit(dom[i]);
    return true;
}

// Full macro ladder with max_attempts=1 per level (mirrors run_macro).
static bool macro_run_ladder(int64_t cx, int64_t cy, int64_t cz, uint64_t seed,
                             const uint8_t *buckets, uint8_t *out_tiles,
                             uint32_t &attempts, int &last_tol) {
    for (int level = 0; level < 4; ++level) {
        const int tol = MACRO_LADDER[level];
        int used = 0;
        const bool ok = macro_attempt(cx, cy, cz, seed, buckets, tol,
                                      out_tiles, used);
        ++attempts;
        last_tol = used;
        if (ok) return true;
    }
    return false;
}

// Per-fine-cell macro boundary mask (callback for wfc::hier_mask_fn).
static uint64_t fine_mask_for_cell(uint32_t cell) {
    const int x = (int)(cell >> 6);
    const int y = (int)((cell >> 3) & 7);
    const int z = (int)(cell & 7);
    const int midx = ((x >> 1) << 4) | ((y >> 1) << 2) | (z >> 1);
    const int mt = current_mtiles[midx];
    const int sx = x & 1, sy = y & 1, sz = z & 1;
    uint64_t d = wfc::full_mask;
    for (int axis = 0; axis < 3; ++axis) {
        int direction;
        if (axis == 0) direction = (sx == 0) ? NX : PX;
        else if (axis == 1) direction = (sy == 0) ? NY : PY;
        else direction = (sz == 0) ? NZ : PZ;
        int q;
        if (axis == 0) q = (sy << 1) | sz;
        else if (axis == 1) q = (sx << 1) | sz;
        else q = (sx << 1) | sy;
        const int s = (int)((macro_face[direction][mt] >> (4 * q)) & 0xF);
        d &= wfc::socket_ok[0][direction][s];
        if (!d) break;
    }
    return d;
}

// Per-fine-cell macro sub-block density bucket (callback for hier_bucket_fn).
static uint8_t fine_bucket_for_cell(uint32_t cell) {
    const int x = (int)(cell >> 6);
    const int y = (int)((cell >> 3) & 7);
    const int z = (int)(cell & 7);
    const int midx = ((x >> 1) << 4) | ((y >> 1) << 2) | (z >> 1);
    const int mt = current_mtiles[midx];
    const int sub = ((x & 1) << 2) | ((y & 1) << 1) | (z & 1);
    return (uint8_t)((macro_sub_buckets[mt] >> (4 * sub)) & 0xF);
}

static bool fine_constraints_valid(const uint8_t *mtiles) {
    for (int i = 0; i < MNC; ++i) {
        current_mtiles[i] = mtiles[i];
        if ((uint32_t)mtiles[i] >= macro_n_tiles) return false;
    }
    for (uint32_t cell = 0; cell < (uint32_t)wfc::NC; ++cell)
        if (!fine_mask_for_cell(cell)) return false;
    return true;
}

// Fine retry ladder with max_attempts=1 per level (mirrors run_fine).
static bool fine_run_ladder(int64_t cx, int64_t cy, int64_t cz, uint64_t seed,
                            const uint8_t *mtiles, uint32_t &attempts,
                            int &last_tol) {
    const bool masks_ok = fine_constraints_valid(mtiles);
    for (int level = 0; level < 3; ++level) {
        const int tol = FINE_LADDER[level];
        int used = 0;
        bool ok = false;
        if (!masks_ok) {
            used = (tol >= 0) ? tol : 0;
        } else {
            wfc::hier_mask_fn = fine_mask_for_cell;
            wfc::hier_bucket_fn = fine_bucket_for_cell;
            wfc::rng_state = seed * 6364136223846793005ull
                             + 1442695040888963407ull;
            ok = wfc::run_wfc(cx, cy, cz, tol);
            used = (int)wfc::min_tol_used;
        }
        ++attempts;
        last_tol = used;
        if (ok) return true;
    }
    return false;
}

// Outer retry loop (mirrors hierarchical.generate_chunk).  On success commits
// the 64 macro singleton domains to LNH and leaves the fine solution in
// wfc::dom for the caller to store via wfc::store_chunk().
static bool generate_chunk(int64_t cx, int64_t cy, int64_t cz, uint64_t seed,
                           const uint8_t *buckets, uint32_t max_attempts,
                           uint32_t &attempts_out, int &tol_out) {
    if (!max_attempts) max_attempts = 4;
    wfc::hier_mask_fn = nullptr;
    wfc::hier_bucket_fn = nullptr;

    uint8_t mtiles[MNC];
    uint32_t macro_att = 0, fine_att = 0;
    int last_macro_tol = 0, last_fine_tol = 0;

    for (uint32_t outer = 0; outer < max_attempts; ++outer) {
        const uint64_t base = seed + (uint64_t)outer * ATTEMPT_STRIDE;
        const uint64_t macro_seed = base ^ MACRO_SEED_SALT;
        const uint64_t fine_seed = base ^ FINE_SEED_SALT;
        int mtol = 0;
        if (!macro_run_ladder(cx, cy, cz, macro_seed, buckets, mtiles,
                              macro_att, mtol)) {
            last_macro_tol = mtol;
            continue;
        }
        last_macro_tol = mtol;
        int ftol = 0;
        if (!fine_run_ladder(cx, cy, cz, fine_seed, mtiles, fine_att, ftol)) {
            last_fine_tol = ftol;
            continue;
        }
        last_fine_tol = ftol;

        // Commit the macro layer only after both levels succeeded.
        for (int i = 0; i < MNC; ++i) {
            const int mx = i >> 4;
            const int my = (i >> 2) & 3;
            const int mz = i & 3;
            lnh_ins_async(
                wfc::STRUCT,
                macro_cell_key(cx * MACRO_CH + mx, cy * MACRO_CH + my,
                               cz * MACRO_CH + mz),
                1ull << mtiles[i]);
            ++wfc::stat_lookups;
        }
        lnh_sync();

        attempts_out = macro_att + fine_att;
        tol_out = mtol > ftol ? mtol : ftol;
        return true;
    }

    attempts_out = macro_att + fine_att;
    tol_out = last_macro_tol > last_fine_tol ? last_macro_tol : last_fine_tol;
    return false;
}

}  // namespace wfc_hier

#endif
