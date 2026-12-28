#include <string.h>
#include "lnh64.h"
#include "lnh64.hxx"
#include "gpc_io_swk.h"
#include "gpc_handlers.h"
#include "module_defs.h"
#include "common.hxx"
#ifdef MOD_WFC
#include "wfc.hxx"
#endif
#ifdef MOD_WFC_HIER
#include "wfc_hier.hxx"
#endif
#ifdef MOD_CANOPY
#include "canopy.hxx"
#endif
#ifdef MOD_LAYERS
#include "layers.hxx"
#endif
#ifdef MOD_MORTON
#include "morton.hxx"
#endif
#ifdef MOD_GRAPH
#include "graph.hxx"
#endif
#ifdef MOD_PERC
#include "perc.hxx"
#endif
#ifdef MOD_REGIONS
#include "regions.hxx"
#endif
#ifdef MOD_EMIT_WFC
#include "emit_wfc.hxx"
#endif
#ifdef MOD_EMIT_CANOPY
#include "emit_canopy.hxx"
#endif
#ifdef MOD_PRIMITIVES
#include "primitives.hxx"
#include "pruned_geom.hxx"
#endif
#ifdef MOD_PRUNE
#include "prune.hxx"
#endif

extern lnh lnh_core;
volatile unsigned int event_source;

static const uint64_t MAGIC = 0x57464333ull;  // 'WFC3'

static const uint64_t MODULE_MASK =
#ifdef MOD_WFC
    WFC3D_MOD_WFC |
#endif
#ifdef MOD_WFC_HIER
    WFC3D_MOD_WFC_HIER |
#endif
#ifdef MOD_CANOPY
    WFC3D_MOD_CANOPY |
#endif
#ifdef MOD_LAYERS
    WFC3D_MOD_LAYERS |
#endif
#ifdef MOD_EMIT_WFC
    WFC3D_MOD_EMIT_WFC |
#endif
#ifdef MOD_EMIT_CANOPY
    WFC3D_MOD_EMIT_CANOPY |
#endif
#ifdef MOD_PRIMITIVES
    WFC3D_MOD_PRIMITIVES |
#endif
#ifdef MOD_PRUNE
    WFC3D_MOD_PRUNE |
#endif
#ifdef MOD_MORTON
    WFC3D_MOD_MORTON |
#endif
#ifdef MOD_GRAPH
    WFC3D_MOD_GRAPH |
#endif
#ifdef MOD_PERC
    WFC3D_MOD_PERC |
#endif
#ifdef MOD_REGIONS
    WFC3D_MOD_REGIONS |
#endif
    0ull;

// ---------------------------------------------------------------------------
// Wire helpers (message queues carry 64-bit words, host -> GPC and back)
// ---------------------------------------------------------------------------
namespace wire {

static uint64_t words[32];      // header/parameter buffer (max NDW)

static void read(uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) words[i] = mq_receive();
}

static inline int64_t i32(uint32_t i) { return (int64_t)words[i]; }

#ifdef MOD_WFC
// 512 tile ids packed as bytes: 64 words.  Uncollapsed cells (should not
// happen) are sent as 0.
static void send_chunk() {
    for (int w = 0; w < wfc::NC / 8; ++w) {
        uint64_t word = 0;
        for (int b = 0; b < 8; ++b) {
            const uint64_t d = wfc::dom[w * 8 + b];
            const uint64_t tile = d ? (uint64_t)__builtin_ctzll(d) : 0;
            word |= (tile & 0xFFull) << (8 * b);
        }
        mq_send(word);
    }
}
#endif

}  // namespace wire

#if defined(MOD_GRAPH) || defined(MOD_PERC) || defined(MOD_REGIONS)
// Shared request/reply framing for the graph-native Morton modes:
//   request: MAGIC, cx, cy, cz, seed, preset, solidity_q, flags (8 words)
//   reply:   status, stat0, stat1, stat2, 512 packed voxel words
// The 512-word payload uses the same layout as morton_generate_chunk; the
// output layer is struct 6 (layers::S_FINAL), so morton_extract_chunk can
// also retrieve a stored chunk later.
typedef bool (*chunk_gen_fn)(int64_t, int64_t, int64_t, uint64_t, uint32_t,
                             int64_t, uint8_t *, uint32_t *);

static void run_chunk_generator(chunk_gen_fn fn) {
    wire::read(8);
    uint32_t stats[4] = {0, 0, 0, 0};
    uint8_t out[layers::NV];
    bool ok = false;
    if (wire::words[0] == MAGIC) {
        const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
        const uint64_t seed = wire::words[4];
        const uint32_t preset = (uint32_t)wire::words[5];
        int64_t sq = (int64_t)wire::words[6];
        if (sq < 0) sq = 0;
        if (sq > 1000) sq = 1000;
        if (morton::valid_chunk(cx, cy, cz)) {
            ok = fn(cx, cy, cz, seed, preset, sq, out, stats);
        } else {
            mq_send(3u);
            for (int i = 0; i < 3; ++i) mq_send(0u);
            for (uint32_t w = 0; w < layers::WORDS; ++w) mq_send(0ull);
            return;
        }
    } else {
        mq_send(3u);
        for (int i = 0; i < 3; ++i) mq_send(0u);
        for (uint32_t w = 0; w < layers::WORDS; ++w) mq_send(0ull);
        return;
    }
    mq_send(ok ? 0u : 1u);
    mq_send(stats[0]);
    mq_send(stats[1]);
    mq_send(stats[2]);
    for (uint32_t w = 0; w < layers::WORDS; ++w) {
        uint64_t word = 0;
        for (int b = 0; b < 8; ++b)
            word |= (uint64_t)out[w * 8 + b] << (8 * b);
        mq_send(word);
    }
}
#endif

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

// Trivial round trip, used to check the host <-> GPC message queues.
void ping() {
    const uint64_t v = mq_receive();
    const uint64_t w = mq_receive();
    mq_send(v ^ 0xA5A5A5A5A5A5A5A5ull);
    mq_send(w);
}

#ifdef MOD_WFC
// Upload the tileset: face compatibility masks, density priors, border masks.
void init_tileset() {
    wire::read(4);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const uint32_t n_tiles = (uint32_t)wire::words[1];
    const uint32_t n_buckets = (uint32_t)wire::words[2];
    const bool clear_world = wire::words[3] != 0;
    if (!n_tiles || n_tiles > (uint32_t)wfc::MAX_TILES) { mq_send(3); return; }
    if (!n_buckets || n_buckets > (uint32_t)wfc::MAX_BUCKETS) { mq_send(3); return; }

    // Read the tables straight from the queue: the payload is far larger than
    // the small scratch buffer used for headers.  The host's compat words are
    // consumed but not stored: the kernel derives compat from sockets +
    // socket_ok to save 3 KB of RAM (see wfc.hxx).
    for (uint32_t d = 0; d < 6; ++d)
        for (uint32_t t = 0; t < n_tiles; ++t) (void)mq_receive();
    // The host sends sockets tile-major (6 sockets per tile), so they must be
    // read in that order too (the previous direction-major read transposed the
    // whole table, which silently broke every seam constraint).
    for (uint32_t t = 0; t < n_tiles; ++t)
        for (uint32_t d = 0; d < 6; ++d) wfc::sockets[d][t] = (uint8_t)mq_receive();
    for (uint32_t b = 0; b < n_buckets; ++b)
        for (uint32_t t = 0; t < n_tiles; ++t) wfc::prior[b][t] = mq_receive();
    // Per-tile 2x2x2 material layout (one word per tile, 8 bytes little-endian).
    for (uint32_t t = 0; t < n_tiles; ++t) wfc::tile_mats[t] = mq_receive();

    wfc::n_tiles = n_tiles;
    wfc::n_buckets = n_buckets;
    wfc::build_socket_table();
    wfc::full_mask = (n_tiles == 64) ? ~0ull : ((1ull << n_tiles) - 1ull);
    wfc::rng_state = 0x872d30b1eab1cd6eull;
    if (clear_world) lnh_del_str_sync(wfc::STRUCT);

    mq_send(0);
    mq_send(n_tiles);
    mq_send(lnh_get_num(wfc::STRUCT));
}

// Generate one chunk, store it in LNH, return its 512 tile ids.
// Input: header (6 words) + 32 words of packed 4-bit target densities.
void generate_chunk() {
    wire::read(6);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    if (!wfc::n_tiles) { mq_send(2); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint64_t seed = wire::words[4];
    uint32_t max_attempts = (uint32_t)wire::words[5];
    if (!max_attempts) max_attempts = 8;

    wire::read(wfc::NDW);
    for (int i = 0; i < wfc::NDW; ++i) wfc::density[i] = wire::words[i];

    uint64_t dom_buf[wfc::NC];
    wfc::dom = dom_buf;
    wfc::stat_lookups = 0;
    wfc::stat_steps = 0;

    // Retry ladder, so a chunk always exists (the world must never have holes):
    //   1. every boundary cell at the smallest tolerance its neighbours allow;
    //   2. every boundary cell at tol 2 (at most half of a face plane differs);
    //   3. ignore the neighbours altogether (tol 4), a fresh chunk as in an
    //      empty world.  Only reached if the tileset itself is inconsistent.
    static const int ladder[3] = {-1, 2, 4};
    uint32_t attempt = 0, tol_used = 0;
    bool ok = false;
    for (uint32_t level = 0; level < 3 && !ok; ++level) {
        for (uint32_t a = 0; a < max_attempts && !ok; ++a) {
            wfc::rng_state = (seed + a * 0x9E3779B97F4A7C15ull) * 6364136223846793005ull
                             + 1442695040888963407ull;
            ok = wfc::run_wfc(cx, cy, cz, ladder[level]);
            ++attempt;
            tol_used = wfc::min_tol_used;
        }
    }

    mq_send(ok ? 0u : 1u);
    mq_send(tol_used);
    mq_send(attempt);
    mq_send(wfc::stat_lookups);
    mq_send(wfc::stat_steps);
    if (!ok) {                      // no fill at all: report an empty chunk
        for (int i = 0; i < wfc::NC / 8; ++i) mq_send(0);
        return;
    }
    wfc::store_chunk(cx, cy, cz);
    wire::send_chunk();
}

// Read a chunk back from LNH (re-visits, verification, export).
void get_chunk() {
    wire::read(4);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);

    uint64_t dom_buf[wfc::NC];
    wfc::dom = dom_buf;
    uint32_t found = 0;
    for (uint32_t i = 0; i < (uint32_t)wfc::NC; ++i) {
        const bool hit = lnh_search(wfc::STRUCT, wfc::cell_key(cx, cy, cz, i));
        wfc::dom[i] = hit ? lnh_core.result.value : 0;
        found += hit ? 1 : 0;
    }
    mq_send(found == (uint32_t)wfc::NC ? 0u : 4u);
    mq_send(found);
    wire::send_chunk();
}

// Remove a chunk from LNH (cache eviction).  In hierarchical builds this
// also removes the chunk's 64 bit-60-flagged macro domains.
void delete_chunk() {
    wire::read(4);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    for (uint32_t i = 0; i < (uint32_t)wfc::NC; ++i)
        lnh_del_async(wfc::STRUCT, wfc::cell_key(cx, cy, cz, i));
#ifdef MOD_WFC_HIER
    for (uint32_t i = 0; i < (uint32_t)wfc_hier::MNC; ++i) {
        const int mx = (int)(i >> 4);
        const int my = (int)((i >> 2) & 3);
        const int mz = (int)(i & 3);
        lnh_del_async(
            wfc::STRUCT,
            wfc_hier::macro_cell_key(cx * wfc_hier::MACRO_CH + mx,
                                     cy * wfc_hier::MACRO_CH + my,
                                     cz * wfc_hier::MACRO_CH + mz));
    }
#endif
    lnh_sync();
    mq_send(0);
}

// Stored cells / tiles / density buckets.  The cell count is LNH structure 1
// as a whole (in hierarchical builds it includes the macro domains too).
void world_stats() {
    wire::read(1);
    mq_send(lnh_get_num(wfc::STRUCT));
    mq_send(wfc::n_tiles);
    mq_send(wfc::n_buckets);
}

// Debug: the initial (seam-constrained) domains of one chunk, without solving.
// Request: MAGIC, cx, cy, cz, tol (-1 = smallest satisfiable per cell).
// Reply: status, worst tolerance, 512 domain words.
void seam_domains() {
    wire::read(5);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const int tol = (int)wire::i32(4);
    uint64_t dom_buf[wfc::NC];
    wfc::dom = dom_buf;
    wfc::min_tol_used = 0;
    for (int i = 0; i < wfc::NC; ++i) wfc::dom[i] = wfc::full_mask;
    wfc::apply_world_constraints(cx, cy, cz, tol);
    mq_send(0);
    mq_send(wfc::min_tol_used);
    for (int i = 0; i < wfc::NC; ++i) mq_send(wfc::dom[i]);
}

#endif

#ifdef MOD_WFC_HIER
// Upload the macro tileset used by the hierarchical solver.
// Input: MAGIC, n_macro, n_buckets, allowed_mask, then:
//   compat 6*n (d-major), macro_face 6*n (d-major, uint16 in words),
//   sub_buckets n (8 packed 4-bit buckets), priors n_buckets*n (bucket-major).
// Reply: (0, n_macro) or (3, 0) on bad magic/input.
void init_macro_tileset() {
    wire::read(4);
    if (wire::words[0] != MAGIC) { mq_send(3); mq_send(0); return; }
    const uint32_t n_macro = (uint32_t)wire::words[1];
    const uint32_t n_buckets = (uint32_t)wire::words[2];
    const uint64_t allowed = wire::words[3];
    if (!n_macro || n_macro > (uint32_t)wfc::MAX_TILES) {
        mq_send(3);
        mq_send(0);
        return;
    }
    if (!n_buckets || n_buckets > (uint32_t)wfc::MAX_BUCKETS) {
        mq_send(3);
        mq_send(0);
        return;
    }
    // Macro compat is derived from macro_face on the fly (saves 3 KB RAM);
    // the host's compat words are still consumed to keep the wire in sync.
    for (uint32_t d = 0; d < 6; ++d)
        for (uint32_t t = 0; t < n_macro; ++t) (void)mq_receive();
    for (uint32_t d = 0; d < 6; ++d)
        for (uint32_t t = 0; t < n_macro; ++t)
            wfc_hier::macro_face[d][t] = (uint16_t)mq_receive();
    for (uint32_t t = 0; t < n_macro; ++t)
        wfc_hier::macro_sub_buckets[t] = (uint32_t)mq_receive();
    for (uint32_t b = 0; b < n_buckets; ++b)
        for (uint32_t t = 0; t < n_macro; ++t)
            wfc_hier::macro_prior[b][t] = (uint16_t)mq_receive();

    wfc_hier::macro_n_tiles = n_macro;
    wfc_hier::macro_n_buckets = n_buckets;
    wfc_hier::macro_tile_mask =
        (n_macro == 64) ? ~0ull : ((1ull << n_macro) - 1ull);
    wfc_hier::macro_full_mask = allowed & wfc_hier::macro_tile_mask;
    mq_send(0);
    mq_send(n_macro);
}

// Generate one chunk hierarchically: macro 4x4x4 solve then macro-constrained
// fine 8x8x8 solve.  Request: header (6 words) + 4 words packed macro density
// (64 4-bit buckets, macro idx order mx*16+my*4+mz).
// Reply: status, tolerance, attempts, lookups, steps + 64 packed fine tile ids.
void generate_hier_chunk() {
    wire::read(6);
    const bool magic_ok = wire::words[0] == MAGIC;
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint64_t seed = wire::words[4];
    uint32_t max_attempts = (uint32_t)wire::words[5];
    wire::read(4);  // always consume the 4 macro-density words
    if (!magic_ok) {
        mq_send(3u);
        for (int i = 0; i < 4; ++i) mq_send(0u);
        for (int i = 0; i < wfc::NC / 8; ++i) mq_send(0ull);
        return;
    }
    if (!wfc::n_tiles || !wfc_hier::macro_n_tiles) {
        mq_send(2u);
        for (int i = 0; i < 4; ++i) mq_send(0u);
        for (int i = 0; i < wfc::NC / 8; ++i) mq_send(0ull);
        return;
    }
    if (!max_attempts) max_attempts = 4;

    uint8_t mbuckets[wfc_hier::MNC];
    for (int i = 0; i < wfc_hier::MNC; ++i) {
        mbuckets[i] = (uint8_t)(
            (wire::words[i >> 4] >> ((i & 15) * 4)) & 0xF);
    }

    uint64_t dom_buf[wfc::NC];
    wfc::dom = dom_buf;
    wfc::stat_lookups = 0;
    wfc::stat_steps = 0;

    uint32_t attempts = 0;
    int tol_used = 0;
    const bool ok = wfc_hier::generate_chunk(
        cx, cy, cz, seed, mbuckets, max_attempts, attempts, tol_used);
    wfc::hier_mask_fn = nullptr;
    wfc::hier_bucket_fn = nullptr;

    mq_send(ok ? 0u : 1u);
    mq_send((uint64_t)tol_used);
    mq_send(attempts);
    mq_send(wfc::stat_lookups);
    mq_send(wfc::stat_steps);
    if (!ok) {
        for (int i = 0; i < wfc::NC / 8; ++i) mq_send(0ull);
        return;
    }
    wfc::store_chunk(cx, cy, cz);
    wire::send_chunk();
}
#endif

// Micro-benchmark of the LNH operations used by the propagation.
// Uses structure 7 so the world in structure 1 is left untouched.
void bench_lnh() {
    static const uint32_t BS = 7;
    const uint64_t n = mq_receive();
    const uint64_t mode = mq_receive();
    lnh_del_str_sync(BS);
    uint64_t t0 = TSC;
    if (mode == 0) {
        for (uint64_t i = 0; i < n; ++i) lnh_ins_sync(BS, (uint128_t)i, i);
    } else if (mode == 1) {
        for (uint64_t i = 0; i < n; ++i) lnh_search(BS, (uint128_t)((i * 2654435761u) % n));
    } else if (mode == 2) {
        for (uint64_t i = 0; i < n; ++i)
            lnh_ins_sync(BS, (uint128_t)((i * 2654435761u) % n), i + 7);
    } else if (mode == 3) {
        for (uint64_t i = 0; i < n; ++i) lnh_ins_sync(BS, (uint128_t)i, i);
        t0 = TSC;
        for (uint64_t i = 0; i < n; ++i) lnh_search(BS, (uint128_t)i);
    }
    const uint64_t t1 = TSC;
    mq_send(t1 - t0);
    mq_send(lnh_get_num(BS));
    const bool found = lnh_search(BS, (uint128_t)(n - 1));
    mq_send(found ? lnh_core.result.value : 0xFFFFFFFFFFFFFFFFull);
    lnh_del_str_sync(BS);
}

#ifdef MOD_CANOPY
// Generate deterministic 3D canopy arch/trunk overlay for one chunk.
// Input: MAGIC, cx, cy, cz, seed (5 words).
// Reply: status (0) + 128 words (2 bits per voxel: 0=empty, 1=bark, 2=moss).
void canopy_mask() {
    wire::read(5);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint64_t seed = wire::words[4];
    uint64_t out[canopy::MASK_WORDS];
    canopy::compute_chunk(cx, cy, cz, seed, out);
    mq_send(0);
    for (int i = 0; i < canopy::MASK_WORDS; ++i) mq_send(out[i]);
}

#endif

// ---------------------------------------------------------------------------
// Sparse LNH voxel layers (structures 2..7)
// ---------------------------------------------------------------------------

#ifdef MOD_EMIT_WFC
// Materialise a stored WFC chunk into the BASE layer (struct 2).
void layer_emit_wfc() {
    wire::read(4);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    if (!wfc::n_tiles) { mq_send(2); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint32_t count = layers::emit_wfc_chunk(cx, cy, cz);
    mq_send(0u);
    mq_send(count);
}

#endif
#ifdef MOD_EMIT_CANOPY
// Materialise the canopy overlay into the DETAIL layer (struct 5).
void layer_emit_canopy() {
    wire::read(5);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint64_t seed = wire::words[4];
    const uint32_t count = layers::emit_canopy_chunk(cx, cy, cz, seed);
    mq_send(0u);
    mq_send(count);
}

#endif
#ifdef MOD_PRIMITIVES
// Synthetic integer primitives for the LNH-only ablation mode.
// Input: MAGIC, cx, cy, cz, seed, csg_preset.
void layer_emit_primitives() {
    wire::read(6);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint64_t seed = wire::words[4];
    const uint64_t preset = wire::words[5];
    if (preset >= layers::CSG_PRESET_COUNT) { mq_send(3); return; }
    uint32_t counts[4];
    layers::emit_primitives_chunk(cx, cy, cz, seed, (uint32_t)preset, counts);
    mq_send(0u);
    mq_send(counts[0]);
    mq_send(counts[1]);
    mq_send(counts[2]);
    mq_send(counts[3]);
}

#endif
#ifdef MOD_PRIMITIVES
// Synthetic pruned-mode candidate geometry (separate preset set from
// primitives).  Input: MAGIC, cx, cy, cz, seed, pruned_preset.
void layer_emit_pruned() {
    wire::read(6);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint64_t seed = wire::words[4];
    const uint64_t preset = wire::words[5];
    if (preset >= layers::PRUNED_PRESET_COUNT) { mq_send(3); return; }
    uint32_t counts[4];
    layers::emit_pruned_chunk(cx, cy, cz, seed, (uint32_t)preset, counts);
    mq_send(0u);
    mq_send(counts[0]);
    mq_send(counts[1]);
    mq_send(counts[2]);
    mq_send(counts[3]);
}

#endif
#ifdef MOD_LAYERS
// Load a host-provided 16^3 material array into one layer (512 packed words).
void layer_load() {
    wire::read(5);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const uint64_t str = wire::words[1];
    if (str < 2 || str > 7) { mq_send(3); return; }
    const int64_t cx = wire::i32(2), cy = wire::i32(3), cz = wire::i32(4);
    uint32_t count = 0;
    for (uint32_t w = 0; w < layers::WORDS; ++w) {
        const uint64_t word = mq_receive();
        for (int b = 0; b < 8; ++b) {
            const uint8_t mat = (uint8_t)((word >> (8 * b)) & 0xFF);
            if (!mat) continue;
            const uint32_t pos = w * 8 + b;
            const int lx = (int)(pos >> 8);
            const int ly = (int)((pos >> 4) & 15);
            const int lz = (int)(pos & 15);
            lnh_ins_async(str, layers::voxel_key(cx, cy, cz, lx, ly, lz), mat);
            ++count;
        }
    }
    lnh_sync();
    mq_send(0u);
    mq_send(count);
}

#endif
#ifdef MOD_LAYERS
// Hardware set algebra: op 0=AND, 1=OR, 2=NOT; result in R.
void layer_csg() {
    wire::read(5);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int op = (int)wire::i32(1);
    const uint64_t A = wire::words[2], B = wire::words[3], R = wire::words[4];
    if (op < 0 || op > 2 || A < 2 || A > 7 || B < 2 || B > 7 ||
        R < 2 || R > 7 || R == A || R == B) {
        mq_send(3);
        return;
    }
    const uint64_t t0 = TSC;
    const bool ok = layers::apply_csg(op, A, B, R);
    const uint64_t t1 = TSC;
    mq_send(ok ? 0u : 4u);
    mq_send(t1 - t0);
    mq_send(layers::count_records(R));
}

#endif
#ifdef MOD_PRUNE
// LNH BFS reachability pruning on a layer (normally FINAL, struct 6).
// Request: MAGIC, str, scratch, cx, cy, cz, seed_y, flags
//   flags bit0 = restrict to the chunk (cx,cy,cz)
//   flags bit1 = also seed voxels touching a chunk boundary
// Reply: status, cycles, total, kept, pruned, seeds, searches, inserts
void layer_prune() {
    wire::read(8);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const uint64_t str = wire::words[1];
    const uint64_t scratch = wire::words[2];
    if (str < 2 || str > 7 || scratch < 2 || scratch > 7 || str == scratch) {
        mq_send(3);
        return;
    }
    const int64_t cx = wire::i32(3), cy = wire::i32(4), cz = wire::i32(5);
    const int64_t seed_y = wire::i32(6);
    const uint64_t flags = wire::words[7];
    const bool single_chunk = (flags & 1ull) != 0;
    const bool boundary_seeds = (flags & 2ull) != 0;
    layers::PruneStats st;
    const uint64_t t0 = TSC;
    const bool ok = layers::prune_reachable(
        str, scratch, single_chunk, cx, cy, cz, seed_y, boundary_seeds, st);
    const uint64_t t1 = TSC;
    if (!ok) {
        mq_send(4u);
        return;
    }
    mq_send(0u);
    mq_send(t1 - t0);
    mq_send(st.total);
    mq_send(st.kept);
    mq_send(st.pruned);
    mq_send(st.seeds);
    mq_send(st.searches);
    mq_send(st.inserts);
}

#endif
#ifdef MOD_LAYERS
// Stream one chunk of a layer back to the host (512 words = 4096 materials).
void layer_extract() {
    wire::read(5);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const uint64_t str = wire::words[1];
    if (str < 2 || str > 7) { mq_send(3); return; }
    const int64_t cx = wire::i32(2), cy = wire::i32(3), cz = wire::i32(4);
    uint8_t out[layers::NV];
    const uint32_t found = layers::extract_chunk(str, cx, cy, cz, out);
    mq_send(0u);
    mq_send(found);
    for (uint32_t w = 0; w < layers::WORDS; ++w) {
        uint64_t word = 0;
        for (int b = 0; b < 8; ++b)
            word |= (uint64_t)out[w * 8 + b] << (8 * b);
        mq_send(word);
    }
}

#endif
#ifdef MOD_LAYERS
// Clear one layer (2..7) or all layers when struct == 0.
void layer_clear() {
    wire::read(2);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const uint64_t str = wire::words[1];
    if (str == 0) {
        for (uint64_t s = 2; s <= 7; ++s) lnh_del_str_sync(s);
    } else if (str >= 2 && str <= 7) {
        lnh_del_str_sync(str);
    } else {
        mq_send(3);
        return;
    }
    mq_send(0u);
}

#endif
#ifdef MOD_LAYERS
// Record counts of structures 1..7 (ordered traversal; lnh_get_num is
// unreliable after set operations on this firmware).
void layer_stats() {
    wire::read(1);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    for (uint64_t s = 1; s <= 7; ++s) mq_send(layers::count_records(s));
}

#endif
#ifdef MOD_MORTON
// Morton-format world generation: emit one chunk into structs 2..5.
// Request: MAGIC, cx, cy, cz, seed, mode, preset, solidity_q (8 words).
// Reply: status, base, top, carve, detail (counts 0 on error).
void morton_emit_chunk() {
    wire::read(8);
    if (wire::words[0] != MAGIC) {
        mq_send(3u);
        for (int i = 0; i < 4; ++i) mq_send(0u);
        return;
    }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    const uint64_t seed = wire::words[4];
    const uint64_t mode = wire::words[5];
    const uint64_t preset = wire::words[6];
    int64_t sq = (int64_t)wire::words[7];
    if (sq < 0) sq = 0;
    if (sq > 1000) sq = 1000;
    const bool mode_ok = (mode == 0 && preset <= 1) ||
                         (mode == 1 && preset <= 1);
    if (!morton::valid_chunk(cx, cy, cz) || !mode_ok) {
        mq_send(3u);
        for (int i = 0; i < 4; ++i) mq_send(0u);
        return;
    }
    uint32_t counts[4];
    morton::emit_chunk(cx, cy, cz, seed, (uint32_t)mode, (uint32_t)preset,
                       sq, counts);
    mq_send(0u);
    mq_send(counts[0]);
    mq_send(counts[1]);
    mq_send(counts[2]);
    mq_send(counts[3]);
}

#endif
#ifdef MOD_MORTON
// Stream one Morton-keyed chunk from a layer (512 words = 4096 materials).
void morton_extract_chunk() {
    wire::read(5);
    if (wire::words[0] != MAGIC) {
        mq_send(3u);
        mq_send(0u);
        for (uint32_t w = 0; w < layers::WORDS; ++w) mq_send(0ull);
        return;
    }
    const uint64_t str = wire::words[1];
    const int64_t cx = wire::i32(2), cy = wire::i32(3), cz = wire::i32(4);
    if (str < 2 || str > 7 || !morton::valid_chunk(cx, cy, cz)) {
        mq_send(3u);
        mq_send(0u);
        for (uint32_t w = 0; w < layers::WORDS; ++w) mq_send(0ull);
        return;
    }
    uint8_t out[layers::NV];
    const uint32_t found = morton::extract_chunk(str, cx, cy, cz, out);
    mq_send(0u);
    mq_send(found);
    for (uint32_t w = 0; w < layers::WORDS; ++w) {
        uint64_t word = 0;
        for (int b = 0; b < 8; ++b)
            word |= (uint64_t)out[w * 8 + b] << (8 * b);
        mq_send(word);
    }
}

#endif
#ifdef MOD_MORTON
// Full Morton-format chunk: clear layers 2..7, emit, compose via CSG, extract.
// Request: MAGIC, cx, cy, cz, seed, mode, preset, solidity_q (8 words).
// Reply: status, emit_total, final_count, csg_cycles + 512 packed words.
void morton_generate_chunk() {
    wire::read(8);
    bool bad = false;
    int64_t cx = 0, cy = 0, cz = 0;
    uint64_t seed = 0;
    uint64_t mode = 0, preset = 0;
    int64_t sq = 300;
    if (wire::words[0] != MAGIC) {
        bad = true;
    } else {
        cx = wire::i32(1);
        cy = wire::i32(2);
        cz = wire::i32(3);
        seed = wire::words[4];
        mode = wire::words[5];
        preset = wire::words[6];
        sq = (int64_t)wire::words[7];
        if (sq < 0) sq = 0;
        if (sq > 1000) sq = 1000;
        const bool mode_ok = (mode == 0 && preset <= 1) ||
                             (mode == 1 && preset <= 1);
        if (!morton::valid_chunk(cx, cy, cz) || !mode_ok) bad = true;
    }
    if (bad) {
        mq_send(3u);
        mq_send(0u);
        mq_send(0u);
        mq_send(0u);
        for (uint32_t w = 0; w < layers::WORDS; ++w) mq_send(0ull);
        return;
    }

    for (uint64_t s = 2; s <= 7; ++s) lnh_del_str_sync(s);
    uint32_t counts[4];
    const uint32_t emit_total =
        morton::emit_chunk(cx, cy, cz, seed, (uint32_t)mode,
                           (uint32_t)preset, sq, counts);

    const uint64_t t0 = TSC;
    const bool ok1 = layers::apply_csg(1, layers::S_TOP, layers::S_BASE,
                                       layers::S_FINAL);
    const bool ok2 = layers::apply_csg(2, layers::S_FINAL, layers::S_CARVE,
                                       layers::S_SCRATCH);
    const bool ok3 = layers::apply_csg(1, layers::S_DETAIL, layers::S_SCRATCH,
                                       layers::S_FINAL);
    const uint64_t t1 = TSC;
    if (!(ok1 && ok2 && ok3)) {
        mq_send(4u);
        mq_send(0u);
        mq_send(0u);
        mq_send(t1 - t0);
        for (uint32_t w = 0; w < layers::WORDS; ++w) mq_send(0ull);
        return;
    }
    const uint32_t final_count = layers::count_records(layers::S_FINAL);
    uint8_t out[layers::NV];
    morton::extract_chunk(layers::S_FINAL, cx, cy, cz, out);
    mq_send(0u);
    mq_send(emit_total);
    mq_send(final_count);
    mq_send(t1 - t0);
    for (uint32_t w = 0; w < layers::WORDS; ++w) {
        uint64_t word = 0;
        for (int b = 0; b < 8; ++b)
            word |= (uint64_t)out[w * 8 + b] << (8 * b);
        mq_send(word);
    }
}

#endif
#ifdef MOD_GRAPH
void graph_generate_chunk() { run_chunk_generator(graph::generate_chunk); }
#endif
#ifdef MOD_PERC
void perc_generate_chunk() { run_chunk_generator(perc::generate_chunk); }
#endif
#ifdef MOD_REGIONS
void regions_generate_chunk() { run_chunk_generator(regions::generate_chunk); }
#endif
// Kernel ABI version and compiled module bitmask.
void kernel_info() {
    wire::read(1);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    mq_send(0u);
    mq_send(WFC3D_ABI_VERSION);
    mq_send(MODULE_MASK);
}

int main() {
    lnh_init();
    for (;;) {
        while (!gpc_start());
        event_source = gpc_config();
        if (event_source == __event__(ping)) ping();
#ifdef MOD_WFC
        if (event_source == __event__(init_tileset)) init_tileset();
        if (event_source == __event__(generate_chunk)) generate_chunk();
        if (event_source == __event__(get_chunk)) get_chunk();
        if (event_source == __event__(delete_chunk)) delete_chunk();
        if (event_source == __event__(world_stats)) world_stats();
        if (event_source == __event__(seam_domains)) seam_domains();
#endif
#ifdef MOD_WFC_HIER
        if (event_source == __event__(init_macro_tileset)) init_macro_tileset();
        if (event_source == __event__(generate_hier_chunk)) generate_hier_chunk();
#endif
        if (event_source == __event__(bench_lnh)) bench_lnh();
#ifdef MOD_CANOPY
        if (event_source == __event__(canopy_mask)) canopy_mask();
#endif
#ifdef MOD_EMIT_WFC
        if (event_source == __event__(layer_emit_wfc)) layer_emit_wfc();
#endif
#ifdef MOD_EMIT_CANOPY
        if (event_source == __event__(layer_emit_canopy)) layer_emit_canopy();
#endif
#ifdef MOD_PRIMITIVES
        if (event_source == __event__(layer_emit_primitives)) layer_emit_primitives();
        if (event_source == __event__(layer_emit_pruned)) layer_emit_pruned();
#endif
#ifdef MOD_LAYERS
        if (event_source == __event__(layer_load)) layer_load();
        if (event_source == __event__(layer_csg)) layer_csg();
#endif
#ifdef MOD_PRUNE
        if (event_source == __event__(layer_prune)) layer_prune();
#endif
#ifdef MOD_LAYERS
        if (event_source == __event__(layer_extract)) layer_extract();
        if (event_source == __event__(layer_clear)) layer_clear();
        if (event_source == __event__(layer_stats)) layer_stats();
#endif
#ifdef MOD_MORTON
        if (event_source == __event__(morton_emit_chunk)) morton_emit_chunk();
        if (event_source == __event__(morton_extract_chunk)) morton_extract_chunk();
        if (event_source == __event__(morton_generate_chunk)) morton_generate_chunk();
#endif
#ifdef MOD_GRAPH
        if (event_source == __event__(graph_generate_chunk)) graph_generate_chunk();
#endif
#ifdef MOD_PERC
        if (event_source == __event__(perc_generate_chunk)) perc_generate_chunk();
#endif
#ifdef MOD_REGIONS
        if (event_source == __event__(regions_generate_chunk)) regions_generate_chunk();
#endif
        if (event_source == __event__(kernel_info)) kernel_info();
        set_gpc_state(READY);
    }
}
