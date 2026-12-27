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
#include "common.hxx"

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
static const uint8_t MAT_CHALK = 4;
static const uint8_t MAT_MOSS  = 5;
static const uint8_t MAT_BARK  = 7;

static inline uint128_t voxel_key(int64_t cx, int64_t cy, int64_t cz,
                                  int lx, int ly, int lz) {
    const uint64_t bx = (uint64_t)(cx + wfc3d::COORD_BIAS) & 0xFFFFull;
    const uint64_t by = (uint64_t)(cy + wfc3d::COORD_BIAS) & 0xFFFFull;
    const uint64_t bz = (uint64_t)(cz + wfc3d::COORD_BIAS) & 0xFFFFull;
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

// Write one voxel's four layer memberships.  Kept as one shared noinline
// function so all geometry emitters stay small in the 64 KB kernel image.
__attribute__((noinline))
static void emit_voxel_layers(int64_t cx, int64_t cy, int64_t cz,
                              int lx, int ly, int lz,
                              bool base_hit, uint8_t base_mat, bool top_hit,
                              bool carve_hit, bool detail_hit,
                              uint32_t counts[4]) {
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

// --- hardware CSG ----------------------------------------------------------
// op: 0 = AND, 1 = OR, 2 = NOT.  Result goes to R after clearing it.
//
// Hardware quirks observed on this firmware (and NOT modelled by the
// emulator's ideal BTreeMap, which is why emulator-only tests used to pass):
//   * Set instructions report an error if a source structure is empty.
//   * lnh_or_sync(POR) returns the right cardinality, but the resulting tree's
//     ordered traversal (get_first/next and NSM) stops at the first leaf
//     boundary.  AND and NOT trees traverse correctly.
//   * Self-AND (AND(X, X, R)) is NOT a reliable copy: it can duplicate or
//     truncate records.  We never use it; copies go through batched
//     traversal + ordinary inserts instead.
//   * PNOT(A, B, R) is unreliable when R < A (destination structure index
//     lower than the source).  In that case we copy A and delete B's keys
//     manually; the normal compose step uses R=7 > A=6 and hardware NOT.
//   * Mixing traversal commands with inserts into another structure can make
//     traversal of set-operation results skip records, so every
//     traverse-then-write loop below batches the reads before the writes.
//
// We therefore implement OR as: copy B (batched inserts), then overwrite/
// insert every A key with its value (A precedence on overlaps).
static bool copy_structure(uint64_t src, uint64_t dst);
static bool merge_insert(uint64_t src, uint64_t dst);
static bool merge_delete(uint64_t src, uint64_t dst);

static bool apply_csg(int op, uint64_t A, uint64_t B, uint64_t R) {
    // Emptiness via traversal: CARDINALITY (lnh_get_num) is unreliable after
    // set operations / interleaved commands.
    const bool a_empty = !lnh_get_first(A);
    const bool b_empty = !lnh_get_first(B);
    if (op == 0) {                       // AND
        lnh_del_str_sync(R);
        if (a_empty || b_empty) return true;
        return lnh_and_sync(A, B, R);
    }
    if (op == 1) {                       // OR
        if (!copy_structure(B, R)) return false;
        if (a_empty) return true;
        return merge_insert(A, R);
    }
    // NOT
    lnh_del_str_sync(R);
    if (a_empty) return true;
    if (b_empty) return copy_structure(A, R);
    if (R > A) return lnh_not_sync(A, B, R);
    // Fallback for R < A where hardware PNOT is unreliable: copy A, then
    // delete every key present in B.
    if (!copy_structure(A, R)) return false;
    return merge_delete(B, R);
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

static const uint32_t COPY_BATCH = 32;

// Insert every (key, value) of src into dst (upsert semantics), traversing src
// in batches so no insert command is interleaved with source traversal.
static bool merge_insert(uint64_t src, uint64_t dst) {
    if (!lnh_get_first(src)) return true;
    uint128_t cur_k = lnh_core.result.key;
    uint64_t cur_v = lnh_core.result.value;
    for (;;) {
        uint128_t keys[COPY_BATCH];
        uint64_t vals[COPY_BATCH];
        uint32_t n = 0;
        bool more = true;
        while (n < COPY_BATCH && more) {
            keys[n] = cur_k;
            vals[n] = cur_v;
            ++n;
            if (lnh_next(src, cur_k)) {
                cur_k = lnh_core.result.key;
                cur_v = lnh_core.result.value;
            } else {
                more = false;
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (!lnh_ins_sync(dst, keys[i], vals[i])) return false;
        }
        if (!more) break;
    }
    return true;
}

// Delete every key of src from dst.  Again batch the reads before the writes.
static bool merge_delete(uint64_t src, uint64_t dst) {
    if (!lnh_get_first(src)) return true;
    uint128_t cur_k = lnh_core.result.key;
    for (;;) {
        uint128_t keys[COPY_BATCH];
        uint32_t n = 0;
        bool more = true;
        while (n < COPY_BATCH && more) {
            keys[n++] = cur_k;
            if (lnh_next(src, cur_k)) {
                cur_k = lnh_core.result.key;
            } else {
                more = false;
            }
        }
        for (uint32_t i = 0; i < n; ++i) lnh_del_sync(dst, keys[i]);
        if (!more) break;
    }
    return true;
}

// Clear dst, then copy src into dst with synchronous inserts.  The result is
// an insert-built structure, so SEARCH and FST/NEXT are reliable on it.
static bool copy_structure(uint64_t src, uint64_t dst) {
    lnh_del_str_sync(dst);
    return merge_insert(src, dst);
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
