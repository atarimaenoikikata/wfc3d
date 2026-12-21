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

static inline uint32_t local_index(int lx, int ly, int lz) {
    return (uint32_t)((lx << 8) | (ly << 4) | lz);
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

static const Blob kDetail[4] = {
    { 10, 26, 10, 2 },
    { 34, 28, 22, 2 },
    { 20, 30, 40, 2 },
    { 46, 24, 28, 2 },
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

                // Ground slab y < 3.
                bool base_hit = (wy < 3);
                bool top_hit = (wy == 2);

                // Solid blobs; top-facing shell gets grass.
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
                }

                // Carve: an X tunnel and a vertical shaft.
                bool carve_hit = false;
                {
                    const int64_t dy = wy - 6;
                    const int64_t dz = wrap48(wz - 10);
                    if (dy * dy + dz * dz <= 9) carve_hit = true;
                }
                {
                    const int64_t dx = wrap48(wx - 24);
                    const int64_t dz = wrap48(wz - 24);
                    if (dx * dx + dz * dz <= 16 && wy >= 0 && wy < 30)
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
        if (!na) {
            if (!nb) return true;
            return lnh_and_sync(B, B, R);
        }
        if (!nb) return lnh_and_sync(A, A, R);
        if (na <= nb) {
            // Copy B, then overwrite/insert all A keys with A values.
            if (!lnh_and_sync(B, B, R)) return false;
            if (!lnh_get_first(A)) return true;
            for (;;) {
                const uint128_t k = lnh_core.result.key;
                const uint64_t v = lnh_core.result.value;
                lnh_ins_sync(R, k, v);
                if (!lnh_next(A, k)) break;
            }
        } else {
            // Copy A, then insert only B keys absent from A.
            if (!lnh_and_sync(A, A, R)) return false;
            if (!lnh_get_first(B)) return true;
            for (;;) {
                const uint128_t k = lnh_core.result.key;
                const uint64_t v = lnh_core.result.value;
                // Use a synchronous insert: mixing async inserts with sync
                // search/next commands races on the LNH command registers.
                if (!lnh_search(A, k)) lnh_ins_sync(R, k, v);
                if (!lnh_next(B, k)) break;
            }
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

// Copy all records of src into dst using ordinary inserts.  Structures built
// by hardware set operations traverse via get_first/next but their search
// index can be incomplete; rebuilding the composed world into a normal
// insert-built structure makes range extraction and searches reliable again.
static uint32_t copy_structure(uint64_t src, uint64_t dst) {
    lnh_del_str_sync(dst);
    if (!lnh_get_first(src)) return 0;
    uint128_t cur_k = lnh_core.result.key;
    uint64_t cur_v = lnh_core.result.value;
    uint32_t total = 0;
    for (;;) {
        uint128_t keys[32];
        uint64_t vals[32];
        uint32_t n = 0;
        bool more = true;
        // Traverse a batch without any intervening insert commands (mixing
        // inserts with traversal commands confuses the LNH command queue).
        while (n < 32 && more) {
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
        for (uint32_t i = 0; i < n; ++i)
            lnh_ins_async(dst, keys[i], vals[i]);
        lnh_sync();
        total += n;
        if (!more) break;
    }
    return total;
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
        if (k >= limit) break;
        if (k >= base) {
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
