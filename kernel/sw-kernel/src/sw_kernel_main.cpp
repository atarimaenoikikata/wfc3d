#include <string.h>
#include "lnh64.h"
#include "lnh64.hxx"
#include "gpc_io_swk.h"
#include "gpc_handlers.h"
#include "wfc.hxx"

extern lnh lnh_core;
volatile unsigned int event_source;

static const uint64_t MAGIC = 0x57464333ull;  // 'WFC3'

// ---------------------------------------------------------------------------
// Wire helpers (message queues carry 64-bit words, host -> GPC and back)
// ---------------------------------------------------------------------------
namespace wire {

static uint64_t words[64];      // small header/parameter buffer

static void read(uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) words[i] = mq_receive();
}

static inline int64_t i32(uint32_t i) { return (int64_t)words[i]; }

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

}  // namespace wire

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
    // the small scratch buffer used for headers.
    for (uint32_t d = 0; d < 6; ++d)
        for (uint32_t t = 0; t < n_tiles; ++t) wfc::compat[d][t] = mq_receive();
    for (uint32_t d = 0; d < 6; ++d)
        for (uint32_t t = 0; t < n_tiles; ++t) wfc::sockets[d][t] = (uint8_t)mq_receive();
    for (uint32_t b = 0; b < n_buckets; ++b)
        for (uint32_t t = 0; t < n_tiles; ++t) wfc::prior[b][t] = mq_receive();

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
// Input: header (6 words) + 8 words of packed 4-bit target densities.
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

    wfc::stat_lookups = 0;
    wfc::stat_steps = 0;

    // Retry ladder: exact seams first, then progressively relaxed ones, so a
    // chunk always exists (the world must never have holes).
    uint32_t attempt = 0, tol_used = 0;
    bool ok = false;
    for (uint32_t tol = 0; tol < 3 && !ok; ++tol) {
        for (uint32_t a = 0; a < max_attempts && !ok; ++a) {
            wfc::rng_state = (seed + a * 0x9E3779B97F4A7C15ull) * 6364136223846793005ull
                             + 1442695040888963407ull;
            ok = wfc::run_wfc(cx, cy, cz, (int)tol);
            ++attempt;
            tol_used = tol;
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

// Remove a chunk from LNH (cache eviction).
void delete_chunk() {
    wire::read(4);
    if (wire::words[0] != MAGIC) { mq_send(3); return; }
    const int64_t cx = wire::i32(1), cy = wire::i32(2), cz = wire::i32(3);
    for (uint32_t i = 0; i < (uint32_t)wfc::NC; ++i)
        lnh_del_async(wfc::STRUCT, wfc::cell_key(cx, cy, cz, i));
    lnh_sync();
    mq_send(0);
}

// Stored cells / tiles / density buckets.
void world_stats() {
    wire::read(1);
    mq_send(lnh_get_num(wfc::STRUCT));
    mq_send(wfc::n_tiles);
    mq_send(wfc::n_buckets);
}

// Micro-benchmark of the LNH operations used by the propagation.
void bench_lnh() {
    const uint64_t n = mq_receive();
    const uint64_t mode = mq_receive();
    lnh_del_str_sync(1);
    uint64_t t0 = TSC;
    if (mode == 0) {
        for (uint64_t i = 0; i < n; ++i) lnh_ins_sync(1, (uint128_t)i, i);
    } else if (mode == 1) {
        for (uint64_t i = 0; i < n; ++i) lnh_search(1, (uint128_t)((i * 2654435761u) % n));
    } else if (mode == 2) {
        for (uint64_t i = 0; i < n; ++i)
            lnh_ins_sync(1, (uint128_t)((i * 2654435761u) % n), i + 7);
    } else if (mode == 3) {
        for (uint64_t i = 0; i < n; ++i) lnh_ins_sync(1, (uint128_t)i, i);
        t0 = TSC;
        for (uint64_t i = 0; i < n; ++i) lnh_search(1, (uint128_t)i);
    }
    const uint64_t t1 = TSC;
    mq_send(t1 - t0);
    mq_send(lnh_get_num(1));
    const bool found = lnh_search(1, (uint128_t)(n - 1));
    mq_send(found ? lnh_core.result.value : 0xFFFFFFFFFFFFFFFFull);
}

int main() {
    lnh_init();
    for (;;) {
        while (!gpc_start());
        event_source = gpc_config();
        if (event_source == __event__(ping)) ping();
        if (event_source == __event__(init_tileset)) init_tileset();
        if (event_source == __event__(generate_chunk)) generate_chunk();
        if (event_source == __event__(get_chunk)) get_chunk();
        if (event_source == __event__(delete_chunk)) delete_chunk();
        if (event_source == __event__(world_stats)) world_stats();
        if (event_source == __event__(bench_lnh)) bench_lnh();
        set_gpc_state(READY);
    }
}
