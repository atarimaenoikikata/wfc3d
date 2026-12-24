#ifndef WFC3D_LAYERS_HXX_
#define WFC3D_LAYERS_HXX_

// ---------------------------------------------------------------------------
// Sparse voxel layers stored in LNH structures 2..7.
//
// The WFC chunk domains stay in structure 1.  A layer is a sparse set of
// voxels keyed by chunk coordinates + a 12-bit local index, with the material
// id in the 64-bit value.  Hardware set algebra (lnh_and/or/not_sync) composes
// layers; ordered traversal (lnh_nsm) extracts a chunk back to the host.
//
// Key layout (same 16-bit biased chunk coordinates as wfc::cell_key):
//   [ cx(16) | cy(16) | cz(16) | lx(4) | lz(4) | ly(4) ]
// ly is in the low bits, so a vertical column is a contiguous key range and a
// whole 16x16x16 chunk is [base, base + 0xFFF].
// ---------------------------------------------------------------------------

#include <string.h>
#include "lnh64.h"
#include "lnh64.hxx"
#include "wfc.hxx"
#include "canopy.hxx"

namespace layers {

static const uint64_t S_WFC    = 1;   // WFC chunk domains (owned by wfc.hxx)
static const uint64_t S_BASE   = 2;   // solid base layer
static const uint64_t S_TOP    = 3;   // top-facing grass shell
static const uint64_t S_CARVE  = 4;   // erosion / tunnel mask
static const uint64_t S_DETAIL = 5;   // canopy / vines / details
static const uint64_t S_FINAL  = 6;   // composed world (scratch result)
static const uint64_t S_SCRATCH = 7;  // extra scratch

static const uint32_t CHUNK_VOX = 16;
static const uint32_t NV = CHUNK_VOX * CHUNK_VOX * CHUNK_VOX;  // 4096
static const uint32_t WORDS = NV / 8;                          // 512

static const uint8_t MAT_STONE = 1;
static const uint8_t MAT_GRASS = 3;
static const uint8_t MAT_MOSS  = 5;
static const uint8_t MAT_BARK  = 7;

static inline uint128_t voxel_key(int64_t cx, int64_t cy, int64_t cz,
                                  int lx, int ly, int lz) {
    const uint64_t bx = (uint64_t)(cx + wfc::COORD_BIAS) & 0xFFFFull;
    const uint64_t by = (uint64_t)(cy + wfc::COORD_BIAS) & 0xFFFFull;
    const uint64_t bz = (uint64_t)(cz + wfc::COORD_BIAS) & 0xFFFFull;
    const uint64_t local = ((uint64_t)(lx & 15) << 8) |
                           ((uint64_t)(lz & 15) << 4) |
                           (uint64_t)(ly & 15);
    return (static_cast<uint128_t>(bx) << 44) |
           (static_cast<uint128_t>(by) << 28) |
           (static_cast<uint128_t>(bz) << 12) |
           static_cast<uint128_t>(local);
}

static inline uint128_t chunk_base(int64_t cx, int64_t cy, int64_t cz) {
    return voxel_key(cx, cy, cz, 0, 0, 0);
}

// Materialise the stored WFC cells of one chunk into the BASE layer.
static uint32_t emit_wfc_chunk(int64_t cx, int64_t cy, int64_t cz) {
    uint32_t count = 0;
    for (int x = 0; x < wfc::CH; ++x) {
        for (int y = 0; y < wfc::CH; ++y) {
            for (int z = 0; z < wfc::CH; ++z) {
                const uint32_t idx = wfc::idx_of(x, y, z);
                if (!lnh_search(wfc::STRUCT, wfc::cell_key(cx, cy, cz, idx)))
                    continue;
                const uint64_t domain = lnh_core.result.value;
                if (!domain) continue;
                const int tile = __builtin_ctzll(domain);
                if ((uint32_t)tile >= wfc::n_tiles) continue;
                const uint64_t mats = wfc::tile_mats[tile];
                for (int dx = 0; dx < 2; ++dx) {
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dz = 0; dz < 2; ++dz) {
                            const int vi = dx * 4 + dy * 2 + dz;
                            const uint8_t mat = (uint8_t)((mats >> (8 * vi)) & 0xFF);
                            if (!mat) continue;
                            const int lx = 2 * x + dx;
                            const int ly = 2 * y + dy;
                            const int lz = 2 * z + dz;
                            lnh_ins_async(S_BASE, voxel_key(cx, cy, cz, lx, ly, lz), mat);
                            ++count;
                        }
                    }
                }
            }
        }
    }
    lnh_sync();
    return count;
}

// Materialise the deterministic canopy overlay into the DETAIL layer.
static uint32_t emit_canopy_chunk(int64_t cx, int64_t cy, int64_t cz, uint64_t seed) {
    static uint64_t mask[canopy::MASK_WORDS];
    canopy::compute_chunk(cx, cy, cz, seed, mask);
    uint32_t count = 0;
    for (int lx = 0; lx < 16; ++lx) {
        for (int ly = 0; ly < 16; ++ly) {
            for (int lz = 0; lz < 16; ++lz) {
                const int idx = lx * 256 + ly * 16 + lz;
                const uint64_t code = (mask[idx >> 5] >> ((idx & 31) * 2)) & 3ull;
                if (!code) continue;
                const uint8_t mat = (code == 2) ? MAT_MOSS : MAT_BARK;
                lnh_ins_async(S_DETAIL, voxel_key(cx, cy, cz, lx, ly, lz), mat);
                ++count;
            }
        }
    }
    lnh_sync();
    return count;
}

// --- synthetic primitives (no WFC, no canopy) -----------------------------
// A deliberately tiny integer-only source for the "LNH-only" ablation mode:
// a ground slab, periodic solid blobs, carve tunnels/shafts, moss details and
// a top-facing grass shell.

static inline int32_t wrap48(int64_t d) {
    int32_t m = (int32_t)(d % 48);
    if (m < 0) m += 48;
    if (m > 24) m -= 48;
    return m;
}

struct Blob { int32_t x, y, z, r; };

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

static uint32_t emit_primitives_chunk(int64_t cx, int64_t cy, int64_t cz,
                                      uint32_t counts[4]) {
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    for (int lx = 0; lx < 16; ++lx) {
        const int64_t wx = cx * 16 + lx;
        for (int ly = 0; ly < 16; ++ly) {
            const int64_t wy = cy * 16 + ly;
            for (int lz = 0; lz < 16; ++lz) {
                const int64_t wz = cz * 16 + lz;

                // Thin ground slab y in [0, 3).
                bool base_hit = (wy >= 0 && wy < 3);
                bool top_hit = (wy == 2);

                // Solid blobs; top-facing shell gets grass.  A short root
                // column connects each blob to the ground so the main shapes
                // form one reachable component.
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
                    if (wy >= 0 && wy <= bl.y &&
                        dx * dx + dz * dz <= 4)
                        base_hit = true;
                }

                // Floating debris rocks (not connected to the ground).
                for (int b = 0; b < 4; ++b) {
                    const Blob& bl = kDebris[b];
                    const int64_t dx = wrap48(wx - bl.x);
                    const int64_t dy = wy - bl.y;
                    const int64_t dz = wrap48(wz - bl.z);
                    if (dx * dx + dy * dy + dz * dz <= (int64_t)bl.r * bl.r)
                        base_hit = true;
                }

                // Carve: crossing tunnels through the ground and a shaft.
                bool carve_hit = false;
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

                // Small moss clusters (detail).
                bool detail_hit = false;
                for (int b = 0; b < 4; ++b) {
                    const Blob& bl = kDetail[b];
                    const int64_t dx = wrap48(wx - bl.x);
                    const int64_t dy = wy - bl.y;
                    const int64_t dz = wrap48(wz - bl.z);
                    if (dx * dx + dy * dy + dz * dz <= (int64_t)bl.r * bl.r) {
                        detail_hit = true;
                        break;
                    }
                }

                const uint128_t key = voxel_key(cx, cy, cz, lx, ly, lz);
                if (base_hit) {
                    lnh_ins_async(S_BASE, key, MAT_STONE);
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

// --- hardware CSG ----------------------------------------------------------
// op: 0 = AND, 1 = OR, 2 = NOT.  Result goes to R after clearing it.
//
// Hardware quirks observed on this firmware:
//   * Set instructions report an error if a source structure is empty.
//   * lnh_or_sync(POR) returns the right cardinality, but the resulting tree's
//     ordered traversal (get_first/next and NSM) stops at the first leaf
//     boundary.  AND and NOT trees traverse correctly.
// We therefore implement OR as: copy A with AND(A,A,R), then walk B in order
// and insert only keys not already in A (keeping A precedence on overlaps).
// AND/NOT results are traversable, and the copy keeps R's tree valid.
static bool apply_csg(int op, uint64_t A, uint64_t B, uint64_t R) {
    lnh_del_str_sync(R);
    const uint32_t na = lnh_get_num(A);
    const uint32_t nb = lnh_get_num(B);
    if (op == 0) {                       // AND
        if (!na || !nb) return true;
        return lnh_and_sync(A, B, R);
    }
    if (op == 1) {                       // OR
        if (!na && !nb) return true;
        if (!na) return lnh_and_sync(B, B, R);
        if (!nb) return lnh_and_sync(A, A, R);
        // Copy B with hardware AND, then overwrite/insert every A key with
        // its value.  No search is needed, which matters because point
        // searches on set-operation results are not fully reliable.
        if (!lnh_and_sync(B, B, R)) return false;
        if (!lnh_get_first(A)) return true;
        for (;;) {
            const uint128_t k = lnh_core.result.key;
            const uint64_t v = lnh_core.result.value;
            lnh_ins_sync(R, k, v);
            if (!lnh_next(A, k)) break;
        }
        return true;
    }
    // NOT
    if (!na) return true;
    if (!nb) return lnh_and_sync(A, A, R);
    return lnh_not_sync(A, B, R);
}

// Count records by ordered traversal (the CARDINALITY register read by
// lnh_get_num is unreliable after set operations / interleaved commands).
static uint32_t count_records(uint64_t str) {
    uint32_t n = 0;
    if (!lnh_get_first(str)) return 0;
    uint128_t k = lnh_core.result.key;
    for (;;) {
        ++n;
        if (!lnh_next(str, k)) break;
        k = lnh_core.result.key;
    }
    return n;
}

// --- LNH BFS reachability / floating-debris pruning -----------------------
// A composed layer (normally FINAL, struct 6) can contain disconnected
// islands left by CSG.  Flood-fill from ground/support voxels and delete
// everything the flood-fill cannot reach.  The BFS is LNH-native:
//
//   * the source/visited set is one LNH structure (values get a temporary
//     VISITED_BIT in bit 63, material stays in the low bits);
//   * the frontier is the SCRATCH structure (struct 7), used as a work queue
//     via FST/DEL/INS;
//   * neighbours are found by arithmetic on the sparse voxel key, including
//     the chunk-boundary offsets (+/-1 ly, +/-16 lz, +/-256 lx, and the
//     corresponding chunk fields when a local coordinate wraps);
//   * membership tests use SEARCH on insert-built structures, because point
//     searches on CSG set-operation results are not reliable on this
//     firmware.  FINAL is therefore normalised in place first with a
//     traversal + INS copy through SCRATCH.
//
// Scope can be the whole structure (all chunks present, so components may
// connect across chunk boundaries) or one chunk.  Seeds are voxels with
// world y <= seed_y (the ground band) and optionally voxels touching a chunk
// boundary (useful when streaming a single chunk whose neighbours are not in
// the layer yet).

static const uint64_t VISITED_BIT = 1ull << 63;

struct PruneStats {
    uint32_t total;
    uint32_t kept;
    uint32_t pruned;
    uint32_t seeds;
    uint32_t searches;
    uint32_t inserts;
};

static inline uint64_t clean_value(uint64_t v) {
    return v & ~VISITED_BIT;
}

static inline bool key_in_chunk(uint128_t k, uint128_t base, uint128_t limit) {
    return k >= base && k < limit;
}

static inline int64_t key_world_y(uint128_t k) {
    const uint64_t by = (uint64_t)((k >> 28) & 0xFFFFull);
    const int64_t cy = (int64_t)by - (int64_t)wfc::COORD_BIAS;
    const int ly = (int)(k & 15ull);
    return cy * 16 + ly;
}

static inline bool key_on_chunk_boundary(uint128_t k) {
    const uint32_t idx = (uint32_t)(k & 0xFFFull);
    const uint32_t lx = (idx >> 8) & 15;
    const uint32_t lz = (idx >> 4) & 15;
    const uint32_t ly = idx & 15;
    return lx == 0 || lx == 15 || lz == 0 || lz == 15 ||
           ly == 0 || ly == 15;
}

// Six 6-connected neighbour keys.  The local fields are packed as
// lx<<8 | lz<<4 | ly; chunk fields are at bits 44 (cx), 28 (cy), 12 (cz).
// Wrapping a local coordinate crosses into the adjacent chunk in the same
// arithmetic, so the same code works for single chunks and multi-chunk sets.
static inline void neighbour_keys(uint128_t k, uint128_t out[6]) {
    const uint32_t idx = (uint32_t)(k & 0xFFFull);
    const uint32_t lx = (idx >> 8) & 15;
    const uint32_t lz = (idx >> 4) & 15;
    const uint32_t ly = idx & 15;
    const uint128_t STEP_X = (uint128_t)1 << 44;
    const uint128_t STEP_Y = (uint128_t)1 << 28;
    const uint128_t STEP_Z = (uint128_t)1 << 12;
    out[0] = lx < 15 ? k + 256
                     : k + STEP_X - (uint128_t)(15 * 256);   // +X
    out[1] = lx > 0  ? k - 256
                     : k - STEP_X + (uint128_t)(15 * 256);   // -X
    out[2] = lz < 15 ? k + 16
                     : k + STEP_Z - (uint128_t)(15 * 16);    // +Z
    out[3] = lz > 0  ? k - 16
                     : k - STEP_Z + (uint128_t)(15 * 16);    // -Z
    out[4] = ly < 15 ? k + 1
                     : k + STEP_Y - (uint128_t)15;           // +Y
    out[5] = ly > 0  ? k - 1
                     : k - STEP_Y + (uint128_t)15;           // -Y
}

// Clear dst, then copy src into dst with synchronous inserts.  The result is
// an insert-built structure, so SEARCH and FST/NEXT are reliable on it.
static bool copy_structure(uint64_t src, uint64_t dst) {
    lnh_del_str_sync(dst);
    if (!lnh_get_first(src)) return true;
    for (;;) {
        const uint128_t k = lnh_core.result.key;
        const uint64_t v = lnh_core.result.value;
        if (!lnh_ins_sync(dst, k, v)) return false;
        if (!lnh_next(src, k)) break;
    }
    return true;
}

// Turn a (possibly set-operation-produced) structure into an insert-built one
// in place, using scratch as temporary storage.
static bool normalize_structure(uint64_t str, uint64_t scratch) {
    if (!copy_structure(str, scratch)) return false;
    lnh_del_str_sync(str);
    if (!copy_structure(scratch, str)) return false;
    lnh_del_str_sync(scratch);
    return true;
}

static bool prune_reachable(uint64_t str, uint64_t scratch,
                            bool single_chunk,
                            int64_t cx, int64_t cy, int64_t cz,
                            int64_t seed_y, bool boundary_seeds,
                            PruneStats &st) {
    st.total = st.kept = st.pruned = st.seeds = 0;
    st.searches = st.inserts = 0;

    // 1. Normalise the source/visited structure in place.
    if (!normalize_structure(str, scratch)) return false;

    const uint128_t base = chunk_base(cx, cy, cz);
    const uint128_t limit = base + (uint128_t)0x1000;

    // 2. Build the seed frontier in SCRATCH from a read-only traversal.
    lnh_del_str_sync(scratch);
    if (lnh_get_first(str)) {
        for (;;) {
            const uint128_t k = lnh_core.result.key;
            const uint64_t v = lnh_core.result.value;
            const bool in_scope = !single_chunk || key_in_chunk(k, base, limit);
            if (in_scope) {
                const bool seed = key_world_y(k) <= seed_y ||
                                  (boundary_seeds && key_on_chunk_boundary(k));
                if (seed) {
                    if (!lnh_ins_sync(scratch, k, clean_value(v))) return false;
                    ++st.seeds;
                    ++st.inserts;
                }
            }
            if (!lnh_next(str, k)) break;
        }
    }

    // 3. Mark seeds as visited in str (SCRATCH is a separate structure, so
    //    updating str while walking the frontier is safe).
    if (lnh_get_first(scratch)) {
        for (;;) {
            const uint128_t k = lnh_core.result.key;
            ++st.searches;
            if (lnh_search(str, k)) {
                const uint64_t v = lnh_core.result.value;
                if (!(v & VISITED_BIT)) {
                    if (!lnh_ins_sync(str, k, v | VISITED_BIT)) return false;
                    ++st.inserts;
                }
            }
            if (!lnh_next(scratch, k)) break;
        }
    }

    // 4. BFS: pop the smallest frontier key, test its six neighbours against
    //    the source, mark and enqueue every newly discovered voxel.
    for (;;) {
        if (!lnh_get_first(scratch)) break;
        const uint128_t k = lnh_core.result.key;
        lnh_del_sync(scratch, k);
        uint128_t nb[6];
        neighbour_keys(k, nb);
        for (int d = 0; d < 6; ++d) {
            const uint128_t nk = nb[d];
            if (single_chunk && !key_in_chunk(nk, base, limit)) continue;
            ++st.searches;
            if (!lnh_search(str, nk)) continue;
            const uint64_t nv = lnh_core.result.value;
            if (nv & VISITED_BIT) continue;
            if (!lnh_ins_sync(str, nk, nv | VISITED_BIT)) return false;
            if (!lnh_ins_sync(scratch, nk, clean_value(nv))) return false;
            st.inserts += 2;
        }
    }

    // 5. Prune unvisited keys and strip the temporary visited bit.  Save the
    //    next key before modifying the current one; reload it with SEARCH
    //    (reliable on the insert-built structure).
    if (lnh_get_first(str)) {
        for (;;) {
            const uint128_t k = lnh_core.result.key;
            const uint64_t v = lnh_core.result.value;
            const bool in_scope = !single_chunk || key_in_chunk(k, base, limit);
            const bool has_next = lnh_next(str, k);
            const uint128_t next_k = has_next ? lnh_core.result.key : (uint128_t)0;
            if (in_scope) {
                ++st.total;
                if (v & VISITED_BIT) {
                    ++st.kept;
                    const uint64_t clean = clean_value(v);
                    if (clean != v) {
                        if (!lnh_ins_sync(str, k, clean)) return false;
                        ++st.inserts;
                    }
                } else {
                    ++st.pruned;
                    lnh_del_sync(str, k);
                }
            }
            if (!has_next) break;
            ++st.searches;
            if (!lnh_search(str, next_k)) break;
        }
    }
    lnh_del_str_sync(scratch);
    return true;
}

// --- ordered chunk extraction ---------------------------------------------
// Walk the structure in key order with get_first/next (the only traversal that
// is reliable on set-operation results on this firmware), filter to the
// chunk's contiguous key range, and fill a 16^3 material array indexed
// x*256 + y*16 + z (the same order as the renderer payload).
static uint32_t extract_chunk(uint64_t str, int64_t cx, int64_t cy, int64_t cz,
                              uint8_t *out) {
    memset(out, 0, NV);
    uint32_t found = 0;
    const uint128_t base = chunk_base(cx, cy, cz);
    const uint128_t limit = base + (uint128_t)0x1000;
    if (!lnh_get_first(str)) return 0;
    for (;;) {
        const uint128_t k = lnh_core.result.key;
        // Traversal of set-operation results is not guaranteed to be in
        // global key order across leaf boundaries, so scan the whole
        // structure and filter instead of stopping at the upper bound.
        if (k >= base && k < limit) {
            const uint32_t idx = (uint32_t)(k & 0xFFFull);
            const uint32_t lx = (idx >> 8) & 15;
            const uint32_t lz = (idx >> 4) & 15;
            const uint32_t ly = idx & 15;
            out[(lx << 8) | (ly << 4) | lz] =
                (uint8_t)(lnh_core.result.value & 0xFF);
            ++found;
        }
        if (!lnh_next(str, k)) break;
    }
    return found;
}

}  // namespace layers

#endif
