#ifndef WFC3D_WFC_HXX_
#define WFC3D_WFC_HXX_

// ---------------------------------------------------------------------------
// Wave Function Collapse over a 3D cell lattice, executed on the GPC.
//
// * A chunk is an 8x8x8 lattice of cells; a cell is a 2x2x2 voxel pattern.
// * The variable of the CSP is a cell, its state is a 64-bit domain mask of the
//   tiles that are still possible (one bit set == collapsed).
// * Constraints are the six face sockets of the patterns: two tiles may be face
//   neighbours only if the 4-bit occupancy of their shared plane is identical.
// * Every generated cell of the world lives in LNH structure 1, keyed by a
//   60-bit Morton key of the cell's minimum voxel coordinate (see
//   wfc3d::morton_voxel_key).  Neighbouring chunks are therefore consulted
//   with one B+tree search per boundary cell, and seams always match.
//
// The whole search is integral: the collapse is steered by an integer prior
// table (density bucket -> per-tile weight) computed by the host, so the kernel
// needs no floating point and no state beyond the 512 working domains.
// ---------------------------------------------------------------------------

#include <string.h>
#include "lnh64.h"
#include "lnh64.hxx"
#include "gpc_io_swk.h"
#include "common.hxx"

namespace wfc {

static const int CH = 8;              // cells per chunk side
static const int NC = CH * CH * CH;   // 512 cells per chunk
static const int NW = NC / 64;        // 8 words in a cell bitmap
static const int NDW = NC / 16;       // 32 words of packed 4-bit densities
static const int MAX_TILES = 64;
static const int MAX_BUCKETS = 16;
static const int COORD_BIAS = wfc3d::COORD_BIAS;  // chunk coordinate bias (16-bit field)
static const int STRUCT = 1;          // LNH structure that holds the world

static const int DX[6] = {1, -1, 0, 0, 0, 0};
static const int DY[6] = {0, 0, 1, -1, 0, 0};
static const int DZ[6] = {0, 0, 0, 0, 1, -1};

// --- tileset -------------------------------------------------------------
// compat[d][t] (tiles allowed at d from t) is derived from sockets +
// socket_ok[d^1][sockets[d][t]] to keep the RAM footprint small.
static uint64_t compat_all[6];                 // OR over all tiles (fast path)
static uint8_t  sockets[6][MAX_TILES];         // 4-bit face socket of tile t at d
// socket_ok[d][s]: tiles whose socket at d equals s exactly.  Tolerant seam
// matches (tol > 0, see apply_world_constraints; tol 4 means "any socket
// matches", i.e. the neighbour is ignored) are derived on the fly by OR-ing
// the exact masks, saving 3 KB of RAM for the kernel stack.
static const int MAX_TOL = 4;
static uint64_t socket_ok[6][16];
static uint16_t prior[MAX_BUCKETS][MAX_TILES]; // density-bucket weights (<=65535)
static uint64_t tile_mats[MAX_TILES];          // 8 material bytes per tile
static uint32_t n_tiles = 0;
static uint32_t n_buckets = 1;
static uint64_t full_mask = 0;

// --- working state -------------------------------------------------------
static uint64_t *dom = nullptr;  // domains of the chunk being solved (stack buffer)
static uint8_t  pcache[NC];    // cached popcount of dom[] (MRV needs it often)
static uint64_t dirty[NW];     // cells to propagate in this wave
static uint64_t next_dirty[NW];
static uint64_t density[NDW];  // 4-bit target density per cell
static uint64_t rng_state = 0x872d30b1eab1cd6eull;

// Optional hierarchical-WFC hooks (wfc_hier.hxx).  When non-null these
// callbacks provide per-fine-cell constraints without a 4 KB mask array:
//   hier_mask_fn(i)   allowed-tile mask of cell i (macro boundary sockets)
//   hier_bucket_fn(i) prior density bucket of cell i (macro sub-blocks)
// Both default to nullptr, leaving the plain WFC path bit-identical.
static uint64_t (*hier_mask_fn)(uint32_t idx) = nullptr;
static uint8_t  (*hier_bucket_fn)(uint32_t idx) = nullptr;

// --- statistics ----------------------------------------------------------
static uint64_t stat_lookups = 0;   // LNH operations issued by this request
static uint64_t stat_steps = 0;     // propagation steps

static inline uint32_t idx_of(int x, int y, int z) {
    return (uint32_t)((x << 6) | (y << 3) | z);
}

// Fine-cell key: 60-bit Morton key of the cell's minimum voxel
//   (2*(cx*8+x), 2*(cy*8+y), 2*(cz*8+z)).
// A 16x16x16 chunk's 512 fine cells still occupy the contiguous Morton key
// range [chunk_base, chunk_base + 0x1000).  Macro cells (wfc_hier.hxx) set
// bit 60 to separate their keys from fine keys in LNH structure 1.
static inline uint128_t cell_key(int64_t cx, int64_t cy, int64_t cz, uint32_t idx) {
    const int64_t x = (int64_t)(idx >> 6);
    const int64_t y = (int64_t)((idx >> 3) & 7);
    const int64_t z = (int64_t)(idx & 7);
    const int64_t wx = cx * CH + x;
    const int64_t wy = cy * CH + y;
    const int64_t wz = cz * CH + z;
    return static_cast<uint128_t>(
        wfc3d::morton_voxel_key(2 * wx, 2 * wy, 2 * wz));
}

static inline uint64_t rng_next() {
    rng_state = 6364136223846793005ull * rng_state + 1442695040888963407ull;
    return rng_state >> 17;
}

static inline uint64_t popcount(uint64_t v) { return (uint64_t)__builtin_popcountll(v); }

// OR of the sockets of every tile still present in the domain.
static inline uint64_t allowed_mask(uint64_t d, int dir) {
    // Most domains start out full: skip the loop for that case (this is the
    // hot path of the first propagation wave).
    if (d == full_mask) return compat_all[dir];
    uint64_t m = 0;
    while (d) {
        const int t = __builtin_ctzll(d);
        d &= d - 1;
        m |= socket_ok[dir ^ 1][sockets[dir][t]];
    }
    return m;
}

static inline uint64_t bucket_of(uint32_t idx) {
    if (hier_bucket_fn) return (uint64_t)hier_bucket_fn(idx);
    return (density[idx >> 4] >> ((idx & 15) * 4)) & 0xF;
}

// Read one cell domain from LNH; false when the cell is absent.
static inline bool read_cell(int64_t cx, int64_t cy, int64_t cz, uint32_t idx,
                             uint64_t &domain) {
    ++stat_lookups;
    if (!lnh_search(STRUCT, cell_key(cx, cy, cz, idx))) return false;
    domain = lnh_core.result.value;
    return true;
}

static inline void mark_dirty(uint32_t idx) { dirty[idx >> 6] |= 1ull << (idx & 63); }

static inline void clear_bitmap(uint64_t *bm) {
    for (int i = 0; i < NW; ++i) bm[i] = 0;
}

static inline bool bitmap_empty(const uint64_t *bm) {
    for (int i = 0; i < NW; ++i)
        if (bm[i]) return false;
    return true;
}

// Rebuild socket_ok from the sockets table (called once, on tileset upload).
static void build_socket_table() {
    for (int d = 0; d < 6; ++d)
        for (int s = 0; s < 16; ++s) {
            uint64_t m = 0;
            for (uint32_t t = 0; t < n_tiles; ++t)
                if (sockets[d][t] == s) m |= 1ull << t;
            socket_ok[d][s] = m;
        }
    for (int d = 0; d < 6; ++d) {
        uint64_t m = 0;
        for (uint32_t t = 0; t < n_tiles; ++t)
            m |= socket_ok[d ^ 1][sockets[d][t]];
        compat_all[d] = m;
    }
}

// Tiles whose socket at d differs from s in <= tol bits (derived on the fly).
static inline uint64_t socket_tol(int d, int s, int tol) {
    if (tol <= 0) return socket_ok[d][s];
    uint64_t m = 0;
    for (int s2 = 0; s2 < 16; ++s2)
        if (__builtin_popcount((unsigned)(s2 ^ s)) <= tol)
            m |= socket_ok[d][s2];
    return m;
}

// Constraints from chunks that already exist in the world.  A face whose
// neighbouring chunk has not been generated yet is left unconstrained: the
// world is infinite, so nothing exists beyond it, and the *later* chunk will be
// constrained by this one.  That is what makes seams consistent.
//
// Neighbouring chunks were solved independently, so a 64-tile tileset cannot
// always match all of its neighbours at once.  Exact face matching needs the
// pattern set to be closed under *pairs* of orthogonal faces (chunk edges) and
// under *triples* (chunk corners); triple closure needs at least 128 patterns,
// so a 64-bit domain cannot achieve it.  Instead every boundary cell picks the
// smallest tolerance (0..2) at which its neighbour constraints are satisfiable:
// in practice only the 8 corner and the edge cells of a chunk relax, and a face
// that differs in 1-2 of its 4 voxels is patched on the host (see world.py) so
// the rendered world has no cracks.
static uint32_t min_tol_used = 0;

static inline int imax(int a, int b) { return a > b ? a : b; }

static uint64_t seam_domain(int64_t cx, int64_t cy, int64_t cz, int x, int y, int z,
                            int tol) {
    uint64_t d = full_mask;
    for (int dir = 0; dir < 6; ++dir) {
        const int nx = x + DX[dir], ny = y + DY[dir], nz = z + DZ[dir];
        if (nx >= 0 && nx < CH && ny >= 0 && ny < CH && nz >= 0 && nz < CH)
            continue;   // the neighbour is inside this chunk
        int64_t qx = cx, qy = cy, qz = cz;
        if (nx < 0) qx -= 1;
        if (nx >= CH) qx += 1;
        if (ny < 0) qy -= 1;
        if (ny >= CH) qy += 1;
        if (nz < 0) qz -= 1;
        if (nz >= CH) qz += 1;
        uint64_t ndom = 0;
        if (read_cell(qx, qy, qz, idx_of((nx + CH) % CH, (ny + CH) % CH, (nz + CH) % CH),
                      ndom)) {
            uint64_t allowed = 0;
            for (uint64_t bits = ndom; bits; bits &= bits - 1) {
                const int t = __builtin_ctzll(bits);
                allowed |= socket_tol(dir, sockets[dir ^ 1][t], tol);
            }
            d &= allowed;
        }
    }
    return d;
}

static void apply_world_constraints(int64_t cx, int64_t cy, int64_t cz, int tol) {
    min_tol_used = 0;
    for (int x = 0; x < CH; ++x) {
        for (int y = 0; y < CH; ++y) {
            for (int z = 0; z < CH; ++z) {
                if (x != 0 && x != CH - 1 && y != 0 && y != CH - 1 &&
                    z != 0 && z != CH - 1)
                    continue;
                const uint32_t idx = idx_of(x, y, z);
                // Hierarchical fine solves start from the macro boundary
                // mask, so the per-cell tolerance choice must account for it
                // (AND is commutative; the mask is also applied to interior
                // cells in run_wfc below).
                const uint64_t base = hier_mask_fn ? hier_mask_fn(idx) : full_mask;
                if (tol >= 0) {                 // uniform tolerance
                    uint64_t d = seam_domain(cx, cy, cz, x, y, z, tol);
                    d &= base;
                    dom[idx] = d;
                    min_tol_used = (uint32_t)imax((int)min_tol_used, tol);
                } else {                        // smallest satisfiable tolerance
                    uint64_t d = 0;
                    for (int t = 0; t <= MAX_TOL && !d; ++t) {
                        d = seam_domain(cx, cy, cz, x, y, z, t);
                        d &= base;
                        if (d) min_tol_used = (uint32_t)imax((int)min_tol_used, t);
                    }
                    dom[idx] = d;
                }
                if (!dom[idx]) return;
            }
        }
    }
}

// Level-synchronous constraint propagation.  false means contradiction.
static bool propagate() {
    while (!bitmap_empty(dirty)) {
        uint64_t cur[NW];
        for (int i = 0; i < NW; ++i) { cur[i] = dirty[i]; dirty[i] = 0; }
        for (int w = 0; w < NW; ++w) {
            while (cur[w]) {
                const uint32_t c = (uint32_t)(w * 64 + __builtin_ctzll(cur[w]));
                cur[w] &= cur[w] - 1;
                const int x = (int)(c >> 6), y = (int)((c >> 3) & 7), z = (int)(c & 7);
                uint64_t d = dom[c];
                if (!d) return false;
                for (int dir = 0; dir < 6; ++dir) {
                    const int nx = x + DX[dir], ny = y + DY[dir], nz = z + DZ[dir];
                    if (nx < 0 || nx >= CH || ny < 0 || ny >= CH || nz < 0 || nz >= CH)
                        continue;
                    const uint32_t nc = idx_of(nx, ny, nz);
                    const uint64_t nd = dom[nc] & allowed_mask(d, dir);
                    ++stat_steps;
                    if (nd != dom[nc]) {
                        if (!nd) return false;
                        dom[nc] = nd;
                        pcache[nc] = (uint8_t)popcount(nd);
                        next_dirty[nc >> 6] |= 1ull << (nc & 63);
                    }
                }
            }
        }
        for (int i = 0; i < NW; ++i) { dirty[i] = next_dirty[i]; next_dirty[i] = 0; }
    }
    return true;
}

// Weighted random tile from a domain using the density bucket prior.
static int pick_tile(uint64_t d, uint32_t cell) {
    const uint16_t *w = prior[bucket_of(cell)];
    uint64_t total = 0;
    for (uint64_t bits = d; bits; bits &= bits - 1) total += w[__builtin_ctzll(bits)];
    if (!total) return __builtin_ctzll(d);
    uint64_t r = rng_next() % total;
    for (uint64_t bits = d; bits; bits &= bits - 1) {
        const int t = __builtin_ctzll(bits);
        if (r < w[t]) return t;
        r -= w[t];
    }
    return __builtin_ctzll(d);
}

// One full WFC run over the chunk.  ``tol`` = -1 means "smallest satisfiable
// tolerance per boundary cell", 0..MAX_TOL force a uniform tolerance.
// false means contradiction.
static bool run_wfc(int64_t cx, int64_t cy, int64_t cz, int tol) {
    for (int i = 0; i < NC; ++i) { dom[i] = full_mask; pcache[i] = (uint8_t)n_tiles; }
    clear_bitmap(dirty);
    clear_bitmap(next_dirty);
    apply_world_constraints(cx, cy, cz, tol);
    if (hier_mask_fn) {
        for (int i = 0; i < NC; ++i) dom[i] &= hier_mask_fn((uint32_t)i);
    }
    for (int i = 0; i < NC; ++i) {
        if (!dom[i]) return false;
        pcache[i] = (uint8_t)popcount(dom[i]);
        if (pcache[i] < n_tiles) mark_dirty((uint32_t)i);
    }
    if (!propagate()) return false;

    for (;;) {
        // Minimum remaining values.  Ties are broken by a fresh random draw per
        // candidate: collapsing in raster order would make neighbouring slices
        // repeat the same pattern, which is the classic WFC artefact.
        uint32_t best = NC;
        uint8_t best_pc = 65;
        uint64_t best_draw = 0;
        for (uint32_t i = 0; i < NC; ++i) {
            const uint8_t pc = pcache[i];
            if (pc <= 1 || pc > best_pc) continue;
            const uint64_t draw = rng_next();
            if (pc < best_pc || draw < best_draw) { best_pc = pc; best = i; best_draw = draw; }
        }
        if (best == NC) return true;   // fully collapsed

        const int t = pick_tile(dom[best], best);
        dom[best] = 1ull << t;
        pcache[best] = 1;
        clear_bitmap(dirty);
        mark_dirty(best);
        if (!propagate()) return false;
    }
}

// Store the collapsed chunk into LNH with bulk asynchronous inserts.
static void store_chunk(int64_t cx, int64_t cy, int64_t cz) {
    for (uint32_t i = 0; i < NC; ++i) {
        lnh_ins_async(STRUCT, cell_key(cx, cy, cz, i), dom[i]);
        ++stat_lookups;
    }
    lnh_sync();
}

}  // namespace wfc

#endif
