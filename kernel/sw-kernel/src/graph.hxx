#ifndef WFC3D_GRAPH_HXX_
#define WFC3D_GRAPH_HXX_

// ---------------------------------------------------------------------------
// A-minimal: persistent feature-graph terrain (Morton-format mode "graph").
//
// Contract with sw_kernel_main.cpp:
//   bool graph::generate_chunk(cx, cy, cz, seed, preset, solidity_q,
//                              out[layers::NV], stats[4]);
//
// Persistent region graph (structures 2..5, lazily generated per deterministic
// 4x4x4-chunk region and never wiped per chunk request):
//   S_NODES=2    key = region_key(45) << 6 | node_id(6), value = packed node
//                (x,y,z 6 bits each, r/rv 4 bits each, kind, material, shape).
//                node_id 0 is the region header (value = settings tag);
//                ids 1..6 are face portals (-X,+X,-Y,+Y,-Z,+Z); ids 7.. are
//                BFS-grown main feature nodes.
//   S_EDGES=3    key = from_node_global(51) << 5 | slot(5), value = packed
//                directed edge (target global 51 bits, radius, material, kind).
//                Outgoing edges of a node are one contiguous range scan.
//                slot 0 is reserved for cross-region edges, slots 1.. for
//                internal adjacency.  Both directions are stored; rasterization
//                uses the canonical lower-global-id direction.
//   S_INDEX=4    key = region_key(45) << 9 | octant(3) << 6 | node_id(6),
//                value = packed node.  Used for placement collision/dedup and
//                spatial range queries (8 octant buckets per 64^3 region).
//                A reserved high key holds the settings tag.
//   S_FRONTIER=5 ordered BFS work queue keyed by (depth << 32 | seq), value =
//                node_id, popped with lnh_get_first + lnh_del_sync.
//   S_OUT=6      requested chunk's Morton voxels (cleared per request).
//   S_SCRATCH=7  BFS visited set during region generation (cleared after).
//
// Region coordinates: rx = floor_div(cx + 2, 4); region covers chunks
// rx*4-2 .. rx*4+1 (world origin rx*64 - 32), so chunk (0,0,0) sits in the
// interior of region (0,0,0).  Cross-region edges connect the +face portal of
// a region to the -face portal of its +axis neighbour (both endpoints are pure
// functions of the region coordinates), and a chunk lazily generates/rasterizes
// every region whose expanded bounding box can touch it.
// ---------------------------------------------------------------------------

#include "morton.hxx"

namespace graph {

static const uint64_t S_NODES = 2;      // persistent graph vertices
static const uint64_t S_EDGES = 3;      // persistent edges / adjacency index
static const uint64_t S_INDEX = 4;      // spatial / property index
static const uint64_t S_FRONTIER = 5;   // BFS frontier / work queue
static const uint64_t S_OUT = layers::S_FINAL;      // 6: output voxel layer
static const uint64_t S_SCRATCH = layers::S_SCRATCH; // 7: scratch

static const uint32_t N_PRESETS = 2;    // chambers, bridges

// --- geometry / key constants ----------------------------------------------
static const int64_t R_CHUNKS = 4;             // region = 4x4x4 chunks
static const int64_t R_VOX = 64;               // 64^3 voxels per region
static const int64_t R_HALF_CHUNKS = 2;
static const int64_t R_ORIGIN_OFFSET = 32;     // region world origin = rx*64-32
static const int64_t REGION_BIAS = 8192;       // region coords in [-8192, 8192]
static const int32_t NODE_PAD = 8;             // keep node shapes inside region
static const int32_t RASTER_MARGIN = 12;       // cross-edge/portal halo in voxels
static const uint32_t MAX_NODES = 64;          // ids 0..63
static const uint32_t MAX_SLOTS = 32;          // edge slots per node (0..31)
static const uint64_t TARGET_MASK = (1ull << 51) - 1ull;
static const uint64_t SETTINGS_KEY = 1ull << 58;

static const uint64_t SALT_PORTAL = 0x504F5254414Cull;  // "PORTAL"
static const uint64_t SALT_GRAPH  = 0x4752415048ull;    // "GRAPH"
static const uint64_t SALT_TRUNK  = 0x5452554E4Bull;    // "TRUNK"
static const uint64_t SALT_MAT    = 0x4D4154ull;        // "MAT"

// --- global per-request counters (kernel is single-threaded) ----------------
static uint32_t g_lookups;
static uint32_t g_nodes;
static uint32_t g_edges;

static inline bool q_search(uint64_t str, uint64_t key) {
    ++g_lookups;
    return lnh_search(str, (uint128_t)key);
}
static inline bool q_ngr(uint64_t str, uint64_t key) {
    ++g_lookups;
    return lnh_ngr(str, (uint128_t)key);
}
static inline bool q_next(uint64_t str, uint64_t key) {
    ++g_lookups;
    return lnh_next(str, (uint128_t)key);
}
static inline bool q_first(uint64_t str) {
    ++g_lookups;
    return lnh_get_first(str);
}
static inline uint64_t res_key() {
    return (uint64_t)lnh_core.result.key;
}

// --- integer helpers -------------------------------------------------------
static inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    const int64_t r = a % b;
    if (r < 0) --q;
    return q;
}

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
static inline int64_t max_i64(int64_t a, int64_t b) { return a > b ? a : b; }
static inline int64_t min_i64(int64_t a, int64_t b) { return a < b ? a : b; }

static inline uint64_t rng_next(uint64_t &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}
static inline int32_t rng_range(uint64_t &s, int32_t lo, int32_t hi) {
    const uint64_t r = rng_next(s);
    return lo + (int32_t)(r % (uint64_t)(hi - lo + 1));
}

// --- key layout ------------------------------------------------------------
static inline int64_t region_index(int64_t chunk) {
    return floor_div(chunk + R_HALF_CHUNKS, R_CHUNKS);
}

static inline bool region_valid(int64_t rx, int64_t ry, int64_t rz) {
    return rx >= -REGION_BIAS && rx <= REGION_BIAS &&
           ry >= -REGION_BIAS && ry <= REGION_BIAS &&
           rz >= -REGION_BIAS && rz <= REGION_BIAS;
}

static inline uint64_t region_key(int64_t rx, int64_t ry, int64_t rz) {
    return ((uint64_t)(rx + REGION_BIAS) << 30) |
           ((uint64_t)(ry + REGION_BIAS) << 15) |
           (uint64_t)(rz + REGION_BIAS);
}

static inline void decode_region_origin(uint64_t rk,
                                        int64_t &ox, int64_t &oy, int64_t &oz) {
    const int64_t rx = (int64_t)((rk >> 30) & 0x7FFFull) - REGION_BIAS;
    const int64_t ry = (int64_t)((rk >> 15) & 0x7FFFull) - REGION_BIAS;
    const int64_t rz = (int64_t)(rk & 0x7FFFull) - REGION_BIAS;
    ox = rx * R_VOX - R_ORIGIN_OFFSET;
    oy = ry * R_VOX - R_ORIGIN_OFFSET;
    oz = rz * R_VOX - R_ORIGIN_OFFSET;
}

static inline uint64_t node_key(uint64_t rk, uint32_t id) {
    return (rk << 6) | (uint64_t)(id & 63u);
}
static inline uint64_t hdr_key(uint64_t rk) {
    return rk << 6;
}
static inline uint64_t edge_key(uint64_t from_global, uint32_t slot) {
    return (from_global << 5) | (uint64_t)(slot & (MAX_SLOTS - 1));
}
static inline uint64_t idx_key(uint64_t rk, uint32_t cell, uint32_t id) {
    return (rk << 9) | ((uint64_t)(cell & 7u) << 6) | (uint64_t)(id & 63u);
}
static inline uint32_t cell_of(int32_t x, int32_t y, int32_t z) {
    return (((uint32_t)x >> 5) << 2) | (((uint32_t)y >> 5) << 1) |
           ((uint32_t)z >> 5);
}

// --- packed node / edge records --------------------------------------------
struct NodeInfo {
    int32_t x, y, z, r, rv;
    uint32_t kind, mat, shape;
};

static inline uint64_t pack_node(int32_t x, int32_t y, int32_t z,
                                 int32_t r, int32_t rv, uint32_t kind,
                                 uint32_t mat, uint32_t shape) {
    return (uint64_t)(x & 63) | ((uint64_t)(y & 63) << 6) |
           ((uint64_t)(z & 63) << 12) | ((uint64_t)(r & 15) << 18) |
           ((uint64_t)(rv & 15) << 22) | ((uint64_t)(kind & 3) << 26) |
           ((uint64_t)(mat & 15) << 28) | ((uint64_t)(shape & 3) << 32);
}

static inline NodeInfo unpack_node(uint64_t v) {
    NodeInfo n;
    n.x = (int32_t)(v & 63);
    n.y = (int32_t)((v >> 6) & 63);
    n.z = (int32_t)((v >> 12) & 63);
    n.r = (int32_t)((v >> 18) & 15);
    n.rv = (int32_t)((v >> 22) & 15);
    n.kind = (uint32_t)((v >> 26) & 3);
    n.mat = (uint32_t)((v >> 28) & 15);
    n.shape = (uint32_t)((v >> 32) & 3);
    return n;
}

static inline uint64_t pack_edge(uint64_t target, int32_t r,
                                 int32_t mat, int32_t kind) {
    return (target & TARGET_MASK) | ((uint64_t)(r & 15) << 51) |
           ((uint64_t)(mat & 15) << 55) | ((uint64_t)(kind & 3) << 59);
}

static inline uint64_t settings_tag(uint64_t seed, uint32_t preset,
                                    int64_t sq) {
    const uint64_t h = seed ^ 0x47524150485F4101ull ^
                       ((uint64_t)preset * 0x9E3779B97F4A7C15ull) ^
                       ((uint64_t)sq * 0xC2B2AE3D27D4EB4Full);
    return morton::mix64(h) | 1ull;
}

// --- deterministic portal positions on each region face --------------------
// face: 0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z.  Portal ids are face+1.
static inline void portal_pos(uint64_t seed, uint32_t preset, int64_t sq,
                              int64_t rx, int64_t ry, int64_t rz, int face,
                              int32_t &x, int32_t &y, int32_t &z) {
    const uint64_t salt = SALT_PORTAL ^
        ((uint64_t)preset << 8) ^ (uint64_t)face;
    const uint64_t h = morton::hash3(rx, ry, rz, seed ^ (uint64_t)sq, salt);
    const int32_t inset = 4 + (int32_t)(h & 3ull);       // 4..7 from the face
    const int32_t a = 12 + (int32_t)((h >> 4) % 40ull);  // 12..51
    const int32_t b = 12 + (int32_t)((h >> 12) % 40ull);
    switch (face) {
        case 0: x = inset;        y = a; z = b; break;
        case 1: x = 63 - inset;   y = a; z = b; break;
        case 2: y = inset;        x = a; z = b; break;
        case 3: y = 63 - inset;   x = a; z = b; break;
        case 4: z = inset;        x = a; y = b; break;
        default: z = 63 - inset;  x = a; y = b; break;
    }
}

// --- low-level record inserts ----------------------------------------------
static inline bool insert_node(uint64_t rk, uint32_t id,
                               int32_t x, int32_t y, int32_t z,
                               int32_t r, int32_t rv, uint32_t kind,
                               uint32_t mat, uint32_t shape) {
    const uint64_t v = pack_node(x, y, z, r, rv, kind, mat, shape);
    if (!lnh_ins_sync(S_NODES, (uint128_t)node_key(rk, id), v)) return false;
    const uint32_t cell = cell_of(x, y, z);
    return lnh_ins_sync(S_INDEX, (uint128_t)idx_key(rk, cell, id), v);
}

static inline bool insert_edge_slot(uint64_t from_global, uint32_t slot,
                                    uint64_t to_global, int32_t r,
                                    int32_t mat, int32_t kind) {
    const uint64_t k = edge_key(from_global, slot);
    const uint64_t v = pack_edge(to_global, r, mat, kind);
    return lnh_ins_sync(S_EDGES, (uint128_t)k, v);
}

static inline bool add_edge_pair(uint64_t rk, uint32_t a_id, uint32_t b_id,
                                 int32_t r, int32_t mat, uint8_t slots[64]) {
    const uint64_t a = node_key(rk, a_id);
    const uint64_t b = node_key(rk, b_id);
    if (slots[a_id] < MAX_SLOTS) {
        if (!insert_edge_slot(a, slots[a_id]++, b, r, mat, 0)) return false;
    }
    if (slots[b_id] < MAX_SLOTS) {
        if (!insert_edge_slot(b, slots[b_id]++, a, r, mat, 0)) return false;
    }
    return true;
}

// --- spatial index range query for collision / dedup -----------------------
// Scans the 8 octant buckets around the candidate via ordered NGR/NEXT range
// queries.  Returns collision=true if any node center is within
// (max(r,rv) + max(o.r,o.rv) + gap), and reports the nearest non-excluded node.
static bool spatial_check(uint64_t rk, int32_t x, int32_t y, int32_t z,
                          int32_t r, int32_t rv, int32_t gap,
                          uint32_t exclude_id, bool &collision,
                          uint32_t &near_id, int32_t &near_d2) {
    collision = false;
    near_id = 0;
    near_d2 = 0x7fffffff;
    const int32_t qx = x >> 5, qy = y >> 5, qz = z >> 5;
    const int32_t my_r = r > rv ? r : rv;
    for (int32_t ix = qx - 1; ix <= qx + 1; ++ix) {
        if (ix < 0 || ix > 1) continue;
        for (int32_t iy = qy - 1; iy <= qy + 1; ++iy) {
            if (iy < 0 || iy > 1) continue;
            for (int32_t iz = qz - 1; iz <= qz + 1; ++iz) {
                if (iz < 0 || iz > 1) continue;
                const uint32_t cell =
                    ((uint32_t)ix << 2) | ((uint32_t)iy << 1) | (uint32_t)iz;
                const uint64_t prefix = (rk << 9) | ((uint64_t)cell << 6);
                const uint64_t limit = prefix + 64ull;
                if (!q_ngr(S_INDEX, prefix)) continue;
                for (;;) {
                    const uint64_t k = res_key();
                    if (k >= limit) break;
                    if ((k >> 9) != rk) break;
                    const uint32_t id = (uint32_t)(k & 63u);
                    const NodeInfo o = unpack_node(lnh_core.result.value);
                    const int32_t dx = x - o.x;
                    const int32_t dy = y - o.y;
                    const int32_t dz = z - o.z;
                    const int32_t d2 = dx * dx + dy * dy + dz * dz;
                    const int32_t other_r = o.r > o.rv ? o.r : o.rv;
                    const int32_t sumr = my_r + other_r + gap;
                    // Face portals are tiny graph connectors; main feature
                    // nodes may grow next to them without being rejected.
                    if (o.kind != 1 && d2 <= sumr * sumr) {
                        collision = true;
                        return true;
                    }
                    if (id != exclude_id && d2 < near_d2) {
                        near_d2 = d2;
                        near_id = id;
                    }
                    if (!q_next(S_INDEX, k)) break;
                }
            }
        }
    }
    return true;
}

// --- radius / material choice ----------------------------------------------
static inline void pick_main_node(uint32_t preset, uint64_t &rng,
                                  int32_t &r, int32_t &rv,
                                  uint32_t &mat, uint32_t &shape) {
    if (preset == 0) {                       // chambers: hollow rock shells
        r = rng_range(rng, 3, 6);
        rv = r + rng_range(rng, 0, 2);
        if (rv > 8) rv = 8;
        mat = ((rng_next(rng) & 7ull) < 2ull) ? layers::MAT_CHALK
                                              : layers::MAT_STONE;
        shape = 0;
    } else {                                 // bridges: floating islands
        r = rng_range(rng, 4, 7);
        rv = rng_range(rng, 3, 5);
        if (rv > r) rv = r;
        mat = ((rng_next(rng) & 7ull) < 2ull) ? layers::MAT_CHALK
                                              : layers::MAT_STONE;
        shape = 1;
    }
}

// --- BFS region graph generation -------------------------------------------
static bool generate_region(int64_t rx, int64_t ry, int64_t rz,
                            uint64_t seed, uint32_t preset, int64_t sq,
                            uint64_t tag) {
    const uint64_t rk = region_key(rx, ry, rz);
    lnh_del_str_sync(S_FRONTIER);
    lnh_del_str_sync(S_SCRATCH);

    // Region header (presence + settings tag).
    if (!lnh_ins_sync(S_NODES, (uint128_t)hdr_key(rk), tag)) return false;

    uint8_t slots[MAX_NODES];
    for (uint32_t i = 0; i < MAX_NODES; ++i) slots[i] = 1;

    // Six face portal nodes with fixed ids 1..6.
    const int32_t portal_r = (preset == 0) ? 3 : 2;
    for (int f = 0; f < 6; ++f) {
        int32_t px, py, pz;
        portal_pos(seed, preset, sq, rx, ry, rz, f, px, py, pz);
        if (!insert_node(rk, (uint32_t)(1 + f), px, py, pz,
                         portal_r, portal_r, 1, layers::MAT_STONE, 0))
            return false;
    }

    uint64_t rng = morton::hash3(rx, ry, rz,
                                 seed ^ SALT_GRAPH ^ ((uint64_t)preset << 40),
                                 SALT_GRAPH);
    if (rng == 0) rng = 0x9E3779B97F4A7C15ull;

    int32_t target;
    if (preset == 0) target = 12 + (int32_t)((sq * 20) / 1000);
    else             target = 10 + (int32_t)((sq * 18) / 1000);
    if (target < 8) target = 8;
    if (target > 32) target = 32;

    // Seed main node (id 7) near the region centre.
    int32_t sx = rng_range(rng, 24, 39);
    int32_t sy = rng_range(rng, 24, 39);
    int32_t sz = rng_range(rng, 24, 39);
    int32_t sr, srv;
    uint32_t smat, sshape;
    pick_main_node(preset, rng, sr, srv, smat, sshape);
    if (!insert_node(rk, 7, sx, sy, sz, sr, srv, 0, smat, sshape))
        return false;
    lnh_ins_sync(S_SCRATCH, (uint128_t)node_key(rk, 7), 1);

    uint64_t seq = 1;
    if (!lnh_ins_sync(S_FRONTIER, (uint128_t)seq, 7)) return false;
    ++seq;
    uint32_t main_count = 1;
    uint32_t next_id = 8;

    // BFS growth: pop the min frontier entry, spawn deterministic candidate
    // nodes, reject overlaps via the spatial index, add adjacency edges and
    // enqueue accepted children.
    uint32_t pops = 0;
    const uint32_t max_pops = (uint32_t)target * 10 + 16;
    while (main_count < (uint32_t)target && pops < max_pops) {
        if (!q_first(S_FRONTIER)) break;
        ++pops;
        const uint64_t fkey = res_key();
        const uint32_t parent_id = (uint32_t)(lnh_core.result.value & 63u);
        lnh_del_sync(S_FRONTIER, (uint128_t)fkey);
        if (!q_search(S_NODES, node_key(rk, parent_id))) continue;
        const NodeInfo pn = unpack_node(lnh_core.result.value);
        const int32_t depth = (int32_t)(fkey >> 32);
        bool spawned = false;

        for (int attempt = 0; attempt < 3 && main_count < (uint32_t)target;
             ++attempt) {
            int32_t dx = rng_range(rng, 14, 28);
            if (rng_next(rng) & 1ull) dx = -dx;
            int32_t dz = rng_range(rng, 14, 28);
            if (rng_next(rng) & 1ull) dz = -dz;
            int32_t dy;
            if (preset == 0) {
                dy = rng_range(rng, 10, 22);
            } else {
                dy = rng_range(rng, 6, 18);
            }
            if (rng_next(rng) & 1ull) dy = -dy;
            const int32_t nx = clamp_i32(pn.x + dx, NODE_PAD, 63 - NODE_PAD);
            const int32_t ny = clamp_i32(pn.y + dy, NODE_PAD, 63 - NODE_PAD);
            const int32_t nz = clamp_i32(pn.z + dz, NODE_PAD, 63 - NODE_PAD);

            int32_t r, rv;
            uint32_t mat, shape;
            pick_main_node(preset, rng, r, rv, mat, shape);
            bool coll = false;
            uint32_t near_id = 0;
            int32_t near_d2 = 0;
            spatial_check(rk, nx, ny, nz, r, rv, 3, parent_id,
                          coll, near_id, near_d2);
            if (coll) continue;
            if (next_id >= MAX_NODES) break;

            const uint32_t id = next_id++;
            if (!insert_node(rk, id, nx, ny, nz, r, rv, 0, mat, shape))
                return false;
            lnh_ins_sync(S_SCRATCH, (uint128_t)node_key(rk, id), 1);

            int32_t er;
            uint32_t emat;
            if (preset == 0) {
                er = rng_range(rng, 2, 4);
                emat = (rng_next(rng) & 3ull) ? layers::MAT_STONE
                                              : layers::MAT_CHALK;
            } else {
                er = rng_range(rng, 1, 2);
                emat = layers::MAT_BARK;
            }
            if (!add_edge_pair(rk, parent_id, id, er, (int32_t)emat, slots))
                return false;

            // Occasional extra loop edge to the nearest existing neighbour
            // found by the spatial index query.
            if (near_id >= 1 && near_id < id && near_id != parent_id &&
                (rng_next(rng) & 3ull) == 0ull) {
                int32_t er2 = (preset == 0) ? rng_range(rng, 2, 3)
                                            : rng_range(rng, 1, 2);
                if (!add_edge_pair(rk, id, near_id, er2, (int32_t)emat,
                                   slots))
                    return false;
            }

            const uint64_t fk = ((uint64_t)(depth + 1) << 32) | seq++;
            if (!lnh_ins_sync(S_FRONTIER, (uint128_t)fk, id)) return false;
            ++main_count;
            spawned = true;
        }
        // If all candidate directions were rejected, requeue the parent so
        // the BFS keeps trying from a different position later.
        if (!spawned && main_count < (uint32_t)target) {
            const uint64_t fk = ((uint64_t)depth << 32) | seq++;
            if (!lnh_ins_sync(S_FRONTIER, (uint128_t)fk, parent_id))
                return false;
        }
    }

    // Connect each face portal to a deterministic main node.
    for (int f = 0; f < 6; ++f) {
        const uint32_t pid = (uint32_t)(1 + f);
        const uint32_t mid = 7 + (uint32_t)(rng_next(rng) % main_count);
        const int32_t er = (preset == 0) ? rng_range(rng, 2, 4)
                                         : rng_range(rng, 1, 2);
        const uint32_t emat = (preset == 0) ? layers::MAT_STONE
                                            : layers::MAT_BARK;
        if (!add_edge_pair(rk, pid, mid, er, (int32_t)emat, slots))
            return false;
    }

    // Cross-region edges to the +X/+Y/+Z neighbours, stored in slot 0 of both
    // portal endpoints.  Both endpoints are pure functions of region coords.
    const int32_t cr = (preset == 0) ? 3 : 2;
    const uint32_t cmat = (preset == 0) ? layers::MAT_STONE : layers::MAT_BARK;
    for (int axis = 0; axis < 3; ++axis) {
        int64_t nrx = rx, nry = ry, nrz = rz;
        int face_plus, face_minus;
        if (axis == 0) { nrx = rx + 1; face_plus = 1; face_minus = 0; }
        else if (axis == 1) { nry = ry + 1; face_plus = 3; face_minus = 2; }
        else { nrz = rz + 1; face_plus = 5; face_minus = 4; }
        if (!region_valid(nrx, nry, nrz)) continue;
        const uint64_t nrk = region_key(nrx, nry, nrz);
        const uint64_t a = node_key(rk, (uint32_t)(1 + face_plus));
        const uint64_t b = node_key(nrk, (uint32_t)(1 + face_minus));
        if (!insert_edge_slot(a, 0, b, cr, (int32_t)cmat, 1)) return false;
        if (!insert_edge_slot(b, 0, a, cr, (int32_t)cmat, 1)) return false;
    }

    lnh_del_str_sync(S_FRONTIER);
    lnh_del_str_sync(S_SCRATCH);
    return true;
}

static bool ensure_region(int64_t rx, int64_t ry, int64_t rz,
                          uint64_t seed, uint32_t preset, int64_t sq,
                          uint64_t tag) {
    const uint64_t rk = region_key(rx, ry, rz);
    if (q_search(S_NODES, hdr_key(rk))) {
        return lnh_core.result.value == tag;
    }
    return generate_region(rx, ry, rz, seed, preset, sq, tag);
}

// --- rasterization primitives ----------------------------------------------
struct RasterCtx {
    int64_t cx, cy, cz;
    int64_t wx0, wy0, wz0;
    uint64_t base;
    uint8_t *out;
    uint64_t seed;
    uint32_t preset;
    int64_t sq;
};

static inline void emit_voxel(const RasterCtx &rc, int32_t lx, int32_t ly,
                              int32_t lz, uint8_t mat) {
    const uint64_t key = rc.base |
        morton::interleave12((uint32_t)lx, (uint32_t)ly, (uint32_t)lz);
    lnh_ins_async(S_OUT, (uint128_t)key, (uint64_t)mat);
    rc.out[(lx << 8) | (ly << 4) | lz] = mat;
}

static inline bool ellipsoid_inside(int32_t dx, int32_t dy, int32_t dz,
                                    int32_t r, int32_t rv) {
    const int64_t r2 = (int64_t)r * r;
    const int64_t rv2 = (int64_t)rv * rv;
    return ((int64_t)dx * dx + (int64_t)dz * dz) * rv2 +
           (int64_t)dy * dy * r2 <= r2 * rv2;
}

static inline bool capsule_inside(int64_t px, int64_t py, int64_t pz,
                                  int64_t ax, int64_t ay, int64_t az,
                                  int64_t bx, int64_t by, int64_t bz,
                                  int64_t r) {
    const int64_t vx = bx - ax, vy = by - ay, vz = bz - az;
    const int64_t wx = px - ax, wy = py - ay, wz = pz - az;
    const int64_t len2 = vx * vx + vy * vy + vz * vz;
    const int64_t r2 = r * r;
    if (len2 == 0) return wx * wx + wy * wy + wz * wz <= r2;
    const int64_t t = wx * vx + wy * vy + wz * vz;
    if (t <= 0) return wx * wx + wy * wy + wz * wz <= r2;
    if (t >= len2) {
        const int64_t ux = px - bx, uy = py - by, uz = pz - bz;
        return ux * ux + uy * uy + uz * uz <= r2;
    }
    const int64_t w2 = wx * wx + wy * wy + wz * wz;
    return w2 * len2 - t * t <= r2 * len2;
}

// Rasterize one node (ellipsoid / hollow shell / floating island + trunk).
// Returns true if the node's bounding box intersected the requested chunk.
static bool rasterize_node(const RasterCtx &rc, uint64_t node_global,
                           const NodeInfo &nd,
                           int64_t ox, int64_t oy, int64_t oz) {
    const int64_t ncx = ox + nd.x;
    const int64_t ncy = oy + nd.y;
    const int64_t ncz = oz + nd.z;
    const bool chambers = (rc.preset == 0);
    const bool portal = (nd.kind == 1);

    int32_t trunk_len = 0;
    int32_t trunk_r = 0;
    if (!chambers && !portal) {
        const uint64_t h = morton::hash3(
            (int64_t)(node_global & 0xFFFFFFFFull),
            (int64_t)(node_global >> 32), nd.x, rc.seed, SALT_TRUNK);
        trunk_len = 4 + (int32_t)(h % 10ull);
        trunk_r = 1 + (int32_t)((h >> 8) & 1ull);
    }

    int64_t bx0 = ncx - nd.r, bx1 = ncx + nd.r;
    int64_t by0 = ncy - nd.rv, by1 = ncy + nd.rv;
    int64_t bz0 = ncz - nd.r, bz1 = ncz + nd.r;
    if (trunk_len > 0) by0 -= trunk_len;

    const int64_t xlo = max_i64(bx0, rc.wx0);
    const int64_t xhi = min_i64(bx1, rc.wx0 + 15);
    const int64_t ylo = max_i64(by0, rc.wy0);
    const int64_t yhi = min_i64(by1, rc.wy0 + 15);
    const int64_t zlo = max_i64(bz0, rc.wz0);
    const int64_t zhi = min_i64(bz1, rc.wz0 + 15);
    if (xlo > xhi || ylo > yhi || zlo > zhi) return false;

    const int32_t r = nd.r;
    const int32_t rv = nd.rv;
    const int32_t ir = r > 2 ? r - 2 : 1;
    const int32_t irv = rv > 2 ? rv - 2 : 1;

    for (int64_t wx = xlo; wx <= xhi; ++wx) {
        const int32_t dx = (int32_t)(wx - ncx);
        const int32_t lx = (int32_t)(wx - rc.wx0);
        for (int64_t wy = ylo; wy <= yhi; ++wy) {
            const int32_t dy = (int32_t)(wy - ncy);
            const int32_t ly = (int32_t)(wy - rc.wy0);
            for (int64_t wz = zlo; wz <= zhi; ++wz) {
                const int32_t dz = (int32_t)(wz - ncz);
                const int32_t lz = (int32_t)(wz - rc.wz0);

                bool hit = false;
                uint8_t mat = (uint8_t)nd.mat;
                if (portal) {
                    hit = ellipsoid_inside(dx, dy, dz, r, rv);
                    if (hit) {
                        if (!ellipsoid_inside(dx, dy + 1, dz, r, rv)) {
                            mat = chambers ? (uint8_t)layers::MAT_MOSS
                                           : (uint8_t)layers::MAT_GRASS;
                        }
                    }
                } else if (chambers) {
                    const bool outer = ellipsoid_inside(dx, dy, dz, r, rv);
                    if (outer) {
                        const bool inner = ellipsoid_inside(dx, dy, dz,
                                                            ir, irv);
                        if (!inner) {
                            hit = true;
                            if (!ellipsoid_inside(dx, dy + 1, dz, r, rv))
                                mat = (uint8_t)layers::MAT_MOSS;
                        }
                    }
                } else {
                    if (ellipsoid_inside(dx, dy, dz, r, rv)) {
                        hit = true;
                        if (!ellipsoid_inside(dx, dy + 1, dz, r, rv))
                            mat = (uint8_t)layers::MAT_GRASS;
                    } else if (trunk_len > 0 && dy <= -rv &&
                               dy >= -rv - trunk_len) {
                        if (dx * dx + dz * dz <= trunk_r * trunk_r) {
                            hit = true;
                            mat = (uint8_t)layers::MAT_BARK;
                        }
                    }
                }
                if (hit) emit_voxel(rc, lx, ly, lz, mat);
            }
        }
    }
    lnh_sync();
    return true;
}

static void rasterize_edge(const RasterCtx &rc,
                           int64_t ax, int64_t ay, int64_t az,
                           int64_t bx, int64_t by, int64_t bz,
                           int32_t r, int32_t mat, int32_t kind) {
    const int64_t bminx = min_i64(ax, bx) - r;
    const int64_t bmaxx = max_i64(ax, bx) + r;
    const int64_t bminy = min_i64(ay, by) - r;
    const int64_t bmaxy = max_i64(ay, by) + r;
    const int64_t bminz = min_i64(az, bz) - r;
    const int64_t bmaxz = max_i64(az, bz) + r;
    const int64_t xlo = max_i64(bminx, rc.wx0);
    const int64_t xhi = min_i64(bmaxx, rc.wx0 + 15);
    const int64_t ylo = max_i64(bminy, rc.wy0);
    const int64_t yhi = min_i64(bmaxy, rc.wy0 + 15);
    const int64_t zlo = max_i64(bminz, rc.wz0);
    const int64_t zhi = min_i64(bmaxz, rc.wz0 + 15);
    if (xlo > xhi || ylo > yhi || zlo > zhi) return;

    const bool hollow = (rc.preset == 0) && (r > 2);
    const int32_t inner_r = r > 2 ? r - 2 : 1;
    for (int64_t px = xlo; px <= xhi; ++px) {
        const int32_t lx = (int32_t)(px - rc.wx0);
        for (int64_t py = ylo; py <= yhi; ++py) {
            const int32_t ly = (int32_t)(py - rc.wy0);
            for (int64_t pz = zlo; pz <= zhi; ++pz) {
                const int32_t lz = (int32_t)(pz - rc.wz0);
                bool hit = capsule_inside(px, py, pz, ax, ay, az,
                                          bx, by, bz, r);
                if (hit && hollow) {
                    if (capsule_inside(px, py, pz, ax, ay, az,
                                       bx, by, bz, inner_r))
                        hit = false;
                }
                if (hit) emit_voxel(rc, lx, ly, lz, (uint8_t)mat);
            }
        }
    }
    lnh_sync();
}

struct EdgeRec {
    uint64_t key;
    uint64_t target;
    int32_t r, mat, kind;
};

struct EdgeGeom {
    int64_t ax, ay, az, bx, by, bz;
    int32_t r, mat, kind;
};

static bool edge_hits_chunk(const RasterCtx &rc, const EdgeGeom &e) {
    const int64_t bminx = min_i64(e.ax, e.bx) - e.r;
    const int64_t bmaxx = max_i64(e.ax, e.bx) + e.r;
    const int64_t bminy = min_i64(e.ay, e.by) - e.r;
    const int64_t bmaxy = max_i64(e.ay, e.by) + e.r;
    const int64_t bminz = min_i64(e.az, e.bz) - e.r;
    const int64_t bmaxz = max_i64(e.az, e.bz) + e.r;
    return !(bmaxx < rc.wx0 || bminx > rc.wx0 + 15 ||
             bmaxy < rc.wy0 || bminy > rc.wy0 + 15 ||
             bmaxz < rc.wz0 || bminz > rc.wz0 + 15);
}

// Traverse outgoing edges of one node with an ordered NGR range scan, resolve
// targets in batches, then rasterize the canonical (from < target) direction.
static void rasterize_node_edges(const RasterCtx &rc, uint64_t rk,
                                 int64_t ox, int64_t oy, int64_t oz,
                                 uint64_t from_global, const NodeInfo &nd) {
    (void)rk;
    const uint64_t ek_start = from_global << 5;
    const uint64_t elimit = (from_global + 1) << 5;
    uint64_t cur = ek_start - 1;
    const int64_t ax = ox + nd.x;
    const int64_t ay = oy + nd.y;
    const int64_t az = oz + nd.z;

    for (;;) {
        EdgeRec recs[8];
        int n = 0;
        uint64_t last = cur;
        bool exhausted = false;
        while (n < 8) {
            if (!q_ngr(S_EDGES, last)) { exhausted = true; break; }
            const uint64_t k = res_key();
            if (k >= elimit) { exhausted = true; break; }
            const uint64_t v = lnh_core.result.value;
            recs[n].key = k;
            recs[n].target = v & TARGET_MASK;
            recs[n].r = (int32_t)((v >> 51) & 15);
            recs[n].mat = (int32_t)((v >> 55) & 15);
            recs[n].kind = (int32_t)((v >> 59) & 3);
            ++n;
            last = k;
        }

        EdgeGeom geoms[8];
        int ng = 0;
        for (int i = 0; i < n; ++i) {
            if (from_global >= recs[i].target) continue;
            if (!q_search(S_NODES, recs[i].target)) continue;
            const NodeInfo tn = unpack_node(lnh_core.result.value);
            int64_t tox, toy, toz;
            decode_region_origin(recs[i].target >> 6, tox, toy, toz);
            EdgeGeom &g = geoms[ng];
            g.ax = ax; g.ay = ay; g.az = az;
            g.bx = tox + tn.x;
            g.by = toy + tn.y;
            g.bz = toz + tn.z;
            g.r = recs[i].r;
            g.mat = recs[i].mat;
            g.kind = recs[i].kind;
            if (edge_hits_chunk(rc, g)) {
                ++g_edges;
                ++ng;
            }
        }
        for (int i = 0; i < ng; ++i) {
            const EdgeGeom &g = geoms[i];
            rasterize_edge(rc, g.ax, g.ay, g.az, g.bx, g.by, g.bz,
                           g.r, g.mat, g.kind);
        }
        if (exhausted) break;
        cur = last;
    }
}

static void rasterize_region(const RasterCtx &rc, uint64_t rk,
                             int64_t ox, int64_t oy, int64_t oz) {
    uint64_t cur = rk << 6;          // region header key
    const uint64_t limit = (rk + 1) << 6;
    for (;;) {
        if (!q_ngr(S_NODES, cur)) break;
        const uint64_t k = res_key();
        if (k >= limit) break;
        if ((k >> 6) != rk) break;
        const uint32_t id = (uint32_t)(k & 63u);
        if (id == 0) { cur = k; continue; }
        const NodeInfo nd = unpack_node(lnh_core.result.value);
        if (rasterize_node(rc, k, nd, ox, oy, oz)) ++g_nodes;
        rasterize_node_edges(rc, rk, ox, oy, oz, k, nd);
        cur = k;
    }
}

// --- public entry point ----------------------------------------------------
struct RegionRef {
    uint64_t rk;
    int64_t ox, oy, oz;
};

static inline bool generate_chunk_impl(int64_t cx, int64_t cy, int64_t cz,
                                       uint64_t seed, uint32_t preset,
                                       int64_t sq, uint8_t out[layers::NV],
                                       uint32_t stats[4]) {
    g_lookups = 0;
    g_nodes = 0;
    g_edges = 0;

    const uint64_t tag = settings_tag(seed, preset, sq);
    if (q_search(S_INDEX, SETTINGS_KEY)) {
        if (lnh_core.result.value != tag) {
            lnh_del_str_sync(S_NODES);
            lnh_del_str_sync(S_EDGES);
            lnh_del_str_sync(S_INDEX);
            lnh_del_str_sync(S_FRONTIER);
            lnh_del_str_sync(S_SCRATCH);
            if (!lnh_ins_sync(S_INDEX, (uint128_t)SETTINGS_KEY, tag))
                return false;
        }
    } else {
        if (!lnh_ins_sync(S_INDEX, (uint128_t)SETTINGS_KEY, tag))
            return false;
    }

    memset(out, 0, layers::NV);
    lnh_del_str_sync(S_OUT);

    const int64_t wx0 = cx * 16, wy0 = cy * 16, wz0 = cz * 16;
    const int64_t wx1 = wx0 + 15, wy1 = wy0 + 15, wz1 = wz0 + 15;
    const int64_t rx = region_index(cx);
    const int64_t ry = region_index(cy);
    const int64_t rz = region_index(cz);

    RegionRef refs[27];
    int nrefs = 0;
    for (int drx = -1; drx <= 1; ++drx) {
        for (int dry = -1; dry <= 1; ++dry) {
            for (int drz = -1; drz <= 1; ++drz) {
                const int64_t nrx = rx + drx;
                const int64_t nry = ry + dry;
                const int64_t nrz = rz + drz;
                if (!region_valid(nrx, nry, nrz)) continue;
                const int64_t ox = nrx * R_VOX - R_ORIGIN_OFFSET;
                const int64_t oy = nry * R_VOX - R_ORIGIN_OFFSET;
                const int64_t oz = nrz * R_VOX - R_ORIGIN_OFFSET;
                if (wx1 < ox - RASTER_MARGIN ||
                    wx0 > ox + R_VOX - 1 + RASTER_MARGIN) continue;
                if (wy1 < oy - RASTER_MARGIN ||
                    wy0 > oy + R_VOX - 1 + RASTER_MARGIN) continue;
                if (wz1 < oz - RASTER_MARGIN ||
                    wz0 > oz + R_VOX - 1 + RASTER_MARGIN) continue;
                if (nrefs >= 27) break;
                if (!ensure_region(nrx, nry, nrz, seed, preset, sq, tag))
                    return false;
                refs[nrefs].rk = region_key(nrx, nry, nrz);
                refs[nrefs].ox = ox;
                refs[nrefs].oy = oy;
                refs[nrefs].oz = oz;
                ++nrefs;
            }
        }
    }

    RasterCtx rc;
    rc.cx = cx; rc.cy = cy; rc.cz = cz;
    rc.wx0 = wx0; rc.wy0 = wy0; rc.wz0 = wz0;
    rc.base = morton::chunk_base(cx, cy, cz);
    rc.out = out;
    rc.seed = seed;
    rc.preset = preset;
    rc.sq = sq;

    for (int i = 0; i < nrefs; ++i) {
        rasterize_region(rc, refs[i].rk, refs[i].ox, refs[i].oy, refs[i].oz);
    }
    lnh_sync();

    stats[0] = g_nodes;
    stats[1] = g_edges;
    stats[2] = g_lookups;
    stats[3] = 0;
    return true;
}

static inline bool generate_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t preset, int64_t sq,
                                  uint8_t out[layers::NV],
                                  uint32_t stats[4]) {
    if (preset >= N_PRESETS) {
        memset(out, 0, layers::NV);
        stats[0] = stats[1] = stats[2] = stats[3] = 0;
        return false;
    }
    if (sq < 0) sq = 0;
    if (sq > 1000) sq = 1000;
    return generate_chunk_impl(cx, cy, cz, seed, preset, sq, out, stats);
}

}  // namespace graph

#endif
