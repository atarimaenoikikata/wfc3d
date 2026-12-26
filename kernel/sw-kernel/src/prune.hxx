#ifndef WFC3D_PRUNE_HXX_
#define WFC3D_PRUNE_HXX_

#include "layers.hxx"

namespace layers {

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
    const int64_t cy = (int64_t)by - (int64_t)wfc3d::COORD_BIAS;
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
    //    Batch reads/writes to avoid interleaving traversal and inserts.
    lnh_del_str_sync(scratch);
    if (lnh_get_first(str)) {
        uint128_t cur_k = lnh_core.result.key;
        uint64_t cur_v = lnh_core.result.value;
        for (;;) {
            uint128_t keys[COPY_BATCH];
            uint64_t vals[COPY_BATCH];
            uint32_t n = 0;
            bool more = true;
            while (n < COPY_BATCH && more) {
                const bool in_scope = !single_chunk ||
                                      key_in_chunk(cur_k, base, limit);
                if (in_scope) {
                    const bool seed = key_world_y(cur_k) <= seed_y ||
                        (boundary_seeds && key_on_chunk_boundary(cur_k));
                    if (seed) {
                        keys[n] = cur_k;
                        vals[n] = clean_value(cur_v);
                        ++n;
                        ++st.seeds;
                        ++st.inserts;
                    }
                }
                if (lnh_next(str, cur_k)) {
                    cur_k = lnh_core.result.key;
                    cur_v = lnh_core.result.value;
                } else {
                    more = false;
                }
            }
            for (uint32_t i = 0; i < n; ++i)
                if (!lnh_ins_sync(scratch, keys[i], vals[i])) return false;
            if (!more) break;
        }
    }

    // 3. Mark seeds as visited in str.  Read a batch of frontier keys first,
    //    then update str, so traversal of SCRATCH is not interleaved with
    //    writes to another structure.
    if (lnh_get_first(scratch)) {
        uint128_t cur_k = lnh_core.result.key;
        for (;;) {
            uint128_t keys[COPY_BATCH];
            uint32_t n = 0;
            bool more = true;
            while (n < COPY_BATCH && more) {
                keys[n++] = cur_k;
                if (lnh_next(scratch, cur_k)) {
                    cur_k = lnh_core.result.key;
                } else {
                    more = false;
                }
            }
            for (uint32_t i = 0; i < n; ++i) {
                const uint128_t k = keys[i];
                ++st.searches;
                if (lnh_search(str, k)) {
                    const uint64_t v = lnh_core.result.value;
                    if (!(v & VISITED_BIT)) {
                        if (!lnh_ins_sync(str, k, v | VISITED_BIT))
                            return false;
                        ++st.inserts;
                    }
                }
            }
            if (!more) break;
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

}  // namespace layers

#endif
