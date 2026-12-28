#ifndef WFC3D_REGIONS_HXX_
#define WFC3D_REGIONS_HXX_

// ---------------------------------------------------------------------------
// E: region-graph macro-structure wrapping the Morton field generator
// (Morton-format mode "regions").
//
// Contract with sw_kernel_main.cpp:
//   bool regions::generate_chunk(cx, cy, cz, seed, preset, solidity_q,
//                                out[layers::NV], stats[4]);
//
// * out is the 16^3 material array in renderer order
//   out[(lx << 8) | (ly << 4) | lz].
// * Return false on a hard failure; true on success.
// * stats[0..2] are free-form counters echoed to the host; stats[3] reserved.
// * Output voxel layer lives in structure 6 (layers::S_FINAL); optional
//   persistent region graph/scratch in structures 2..5/7.  The host clears
//   structures 2..7 (layer_clear(0)) on world reset.
//
// LNH layout (region-graph macro structure):
//   struct 2 (S_REGIONS) : region key -> packed 8-byte attributes (relaxed)
//   struct 3 (S_EDGES)   : (region key << 6) | dir -> neighbour region key
//   struct 4 (S_RELAX)   : relaxation double buffer
//   struct 5 (S_INDEX)   : region key -> initial hashed attributes (raw)
//   struct 6 (S_OUT)     : sparse Morton-keyed output voxels
//   struct 7 (S_SCRATCH) : unused scratch
//
// A coarse region is 4x4x4 chunks (64^3 voxels).  Region vertices live on a
// lattice centred at region_vox * r + 32; voxel attributes are trilinearly
// interpolated across the 2x2x2 surrounding region vertices using integer
// weights.  The local region graph is rebuilt deterministically for each
// requested chunk from (seed, preset), with a fixed dependency halo large
// enough that every vertex used by the chunk has the same globally
// deterministic two-pass Laplacian relaxation value regardless of which
// chunk asked for it (exact chunk seams).  The region graph is genuinely used
// to modulate elevation, terrain amplitude, cave density, strata and biome
// materials; geometry/motifs reuse morton.hxx's integer noise and strata.
// ---------------------------------------------------------------------------

#include "morton.hxx"

namespace regions {

static const uint64_t S_REGIONS = 2;    // region graph vertices
static const uint64_t S_EDGES = 3;      // region adjacency
static const uint64_t S_RELAX = 4;      // relaxation double buffer
static const uint64_t S_INDEX = 5;      // raw hashed region attributes
static const uint64_t S_OUT = layers::S_FINAL;      // 6: output voxel layer
static const uint64_t S_SCRATCH = layers::S_SCRATCH; // 7: scratch

static const uint32_t N_PRESETS = 2;    // hills, caverns

static const int64_t REGION_CHUNKS = 4;             // 4x4x4 chunks / region
static const int64_t REGION_VOX = REGION_CHUNKS * 16; // 64 voxels / region
static const int64_t REGION_HALF = REGION_VOX / 2;    // 32 (lattice offset)
static const uint32_t RELAX_PASSES = 2;             // Laplacian passes
static const int64_t WINDOW_R = 1 + RELAX_PASSES;   // 3 (dependency halo)
static const uint32_t RELAX_BATCH = 16;

static const uint64_t SALT_REGION = 0x524547494f4eull; // "REGION"
static const uint64_t SALT_ATTR2 = 0x4154545232ull;    // "ATTR2"
static const uint64_t SALT_MOSS = 0x4d4f5353ull;       // "MOSS"
static const uint64_t SALT_ROUGH = 0x524f554748ull;    // "ROUGH"

// Attribute byte layout (packed little-endian in the 64-bit LNH value):
//   0 biome (0..255, quantised to 4 terrain families)
//   1 elevation offset (centred at 128)
//   2 density bias (centred at 128)
//   3 strata bias (0..255)
//   4 phase / local motif variation (0..255)
//   5 terrain amplitude (0..255)
//   6 auxiliary roughness / chamber bias (0..255)
//   7 material tag / strata variation (0..255)
enum AttrField {
    A_BIOME = 0,
    A_ELEV = 1,
    A_DENSITY = 2,
    A_STRATA = 3,
    A_PHASE = 4,
    A_AMP = 5,
    A_AUX = 6,
    A_TAG = 7,
};

static inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    const int64_t r = a % b;
    if (r < 0) --q;
    return q;
}

// Region coordinates are chunk coords / 4 (range +-8192); 16-bit biased
// fields keep the key ordered and under 48 bits so edges can be keyed as
// (region_key << 6) | dir and scanned as a contiguous range per region.
static inline uint64_t region_key(int64_t rx, int64_t ry, int64_t rz) {
    return ((uint64_t)(rx + 32768) << 32) |
           ((uint64_t)(ry + 32768) << 16) |
           (uint64_t)(rz + 32768);
}

static inline uint64_t raw_attr(int64_t rx, int64_t ry, int64_t rz,
                                uint64_t seed, uint32_t preset) {
    const uint64_t salt =
        SALT_REGION ^ ((uint64_t)preset * 0x9E3779B97F4A7C15ull);
    const uint64_t h0 = morton::hash3(rx, ry, rz, seed, salt);
    const uint64_t h1 = morton::hash3(rx, ry, rz, seed, salt ^ SALT_ATTR2);
    return (h0 & 0xFFFFFFFFull) | (h1 << 32);
}

// Dependency window around the chunk's region: the interpolation uses the
// 2x2x2 vertices in [-1,1]^3; two 6-neighbour Jacobi passes need raw values
// within L1 distance 2 of that cube, i.e. excess = sum(max(|o|-1,0)) <= 2.
static inline bool in_window(int64_t ox, int64_t oy, int64_t oz) {
    int64_t ex = (ox < 0 ? -ox : ox) - 1;
    int64_t ey = (oy < 0 ? -oy : oy) - 1;
    int64_t ez = (oz < 0 ? -oz : oz) - 1;
    if (ex < 0) ex = 0;
    if (ey < 0) ey = 0;
    if (ez < 0) ez = 0;
    return ex + ey + ez <= (int64_t)RELAX_PASSES;
}

static const int8_t DIRS[6][3] = {
    {1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
    {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
};

// Byte-wise Laplacian neighbour averaging: self weight 6, each neighbour 1
// (alpha = 1/2 smoothing, keeping regional identity while blending borders).
static const int RELAX_SELF_W = 6;

static inline uint64_t relax_value(uint64_t self, const uint64_t nb[6],
                                   int deg) {
    if (deg <= 0) return self;
    const int denom = RELAX_SELF_W + deg;
    const int half = denom / 2;
    uint64_t out = 0;
    for (int b = 0; b < 8; ++b) {
        int sum = RELAX_SELF_W * (int)((self >> (8 * b)) & 0xFFull);
        for (int i = 0; i < deg; ++i)
            sum += (int)((nb[i] >> (8 * b)) & 0xFFull);
        int val;
        if (deg == 6) val = (sum + 6) / 12;   // denom 12, rounded
        else val = (sum + half) / denom;
        if (val > 255) val = 255;
        out |= (uint64_t)val << (8 * b);
    }
    return out;
}

// Range-scan the outgoing adjacency edges of one region.  Edge keys are
// (region_key << 6) | dir, so all neighbours form [base, base + 64).
static inline void gather_neighbors(uint64_t edges, uint64_t src,
                                    uint64_t rkey, uint64_t nb[6], int &deg) {
    deg = 0;
    const uint64_t base = rkey << 6;
    if (base == 0) return;
    if (!lnh_ngr(edges, (uint128_t)(base - 1))) return;
    uint128_t ek = lnh_core.result.key;
    uint64_t ev = lnh_core.result.value;
    for (;;) {
        const uint64_t k64 = (uint64_t)ek;
        if (k64 < base || k64 >= base + 64ull) break;
        if (lnh_search(src, (uint128_t)ev)) {
            if (deg < 6) nb[deg++] = lnh_core.result.value;
        }
        const uint128_t cur = ek;
        if (!lnh_next(edges, cur)) break;
        ek = lnh_core.result.key;
        ev = lnh_core.result.value;
    }
}

// One batched relaxation pass: read src + adjacency, write relaxed values to
// dst.  All reads of a batch are batched before writes to dst (prune.hxx
// hardware quirk: never interleave a traversal with writes to another
// structure).
static uint32_t relax_pass(uint64_t src, uint64_t dst, uint64_t edges) {
    lnh_del_str_sync(dst);
    uint32_t updates = 0;
    if (!lnh_get_first(src)) return 0;
    uint128_t cur_k = lnh_core.result.key;
    uint64_t cur_v = lnh_core.result.value;
    for (;;) {
        uint128_t keys[RELAX_BATCH];
        uint64_t vals[RELAX_BATCH];
        uint64_t outv[RELAX_BATCH];
        uint32_t n = 0;
        bool more = true;
        while (n < RELAX_BATCH && more) {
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
            uint64_t nb[6];
            int deg = 0;
            gather_neighbors(edges, src, (uint64_t)keys[i], nb, deg);
            outv[i] = relax_value(vals[i], nb, deg);
            ++updates;
        }
        for (uint32_t i = 0; i < n; ++i)
            lnh_ins_sync(dst, keys[i], outv[i]);
        if (!more) break;
    }
    return updates;
}

static bool build_graph(int64_t rcx, int64_t rcy, int64_t rcz,
                        uint64_t seed, uint32_t preset,
                        uint32_t &n_regions, uint32_t &n_edges) {
    n_regions = 0;
    n_edges = 0;
    for (uint64_t s = S_REGIONS; s <= S_INDEX; ++s) lnh_del_str_sync(s);

    // Vertices: initial attributes are deterministic hashes of region coords.
    for (int64_t ox = -WINDOW_R; ox <= WINDOW_R; ++ox) {
        for (int64_t oy = -WINDOW_R; oy <= WINDOW_R; ++oy) {
            for (int64_t oz = -WINDOW_R; oz <= WINDOW_R; ++oz) {
                if (!in_window(ox, oy, oz)) continue;
                const int64_t rx = rcx + ox;
                const int64_t ry = rcy + oy;
                const int64_t rz = rcz + oz;
                const uint64_t rkey = region_key(rx, ry, rz);
                const uint64_t val = raw_attr(rx, ry, rz, seed, preset);
                lnh_ins_async(S_REGIONS, (uint128_t)rkey, val);
                lnh_ins_async(S_INDEX, (uint128_t)rkey, val);
                ++n_regions;
            }
        }
    }
    // Directed 6-connected adjacency inside the window.
    for (int64_t ox = -WINDOW_R; ox <= WINDOW_R; ++ox) {
        for (int64_t oy = -WINDOW_R; oy <= WINDOW_R; ++oy) {
            for (int64_t oz = -WINDOW_R; oz <= WINDOW_R; ++oz) {
                if (!in_window(ox, oy, oz)) continue;
                const uint64_t rkey =
                    region_key(rcx + ox, rcy + oy, rcz + oz);
                for (uint32_t d = 0; d < 6; ++d) {
                    const int64_t nx = ox + DIRS[d][0];
                    const int64_t ny = oy + DIRS[d][1];
                    const int64_t nz = oz + DIRS[d][2];
                    if (!in_window(nx, ny, nz)) continue;
                    const uint64_t nkey =
                        region_key(rcx + nx, rcy + ny, rcz + nz);
                    const uint64_t ekey = (rkey << 6) | (uint64_t)d;
                    lnh_ins_async(S_EDGES, (uint128_t)ekey, nkey);
                    ++n_edges;
                }
            }
        }
    }
    lnh_sync();
    return true;
}

// Region lattice coordinate for a world voxel coordinate: region r's centre
// is r * 64 + 32.  Returns base index and fractional weight in [0, 63].
static inline void region_coord(int64_t w, int64_t &idx, int &frac) {
    const int64_t a = w - REGION_HALF;
    const int64_t i = floor_div(a, REGION_VOX);
    idx = i;
    frac = (int)(a - i * REGION_VOX);
}

// Trilinear interpolation of the 8 packed attribute bytes at one voxel.
static inline void interp_attrs(const uint8_t c[8][8], int fx, int fy, int fz,
                                int out[8]) {
    const int64_t wx0 = 64 - fx, wx1 = fx;
    const int64_t wy0 = 64 - fy, wy1 = fy;
    const int64_t wz0 = 64 - fz, wz1 = fz;
    for (int f = 0; f < 8; ++f) {
        const int64_t v000 = c[0][f], v100 = c[4][f];
        const int64_t v010 = c[2][f], v110 = c[6][f];
        const int64_t v001 = c[1][f], v101 = c[5][f];
        const int64_t v011 = c[3][f], v111 = c[7][f];
        const int64_t x00 = v000 * wx0 + v100 * wx1;
        const int64_t x10 = v010 * wx0 + v110 * wx1;
        const int64_t x01 = v001 * wx0 + v101 * wx1;
        const int64_t x11 = v011 * wx0 + v111 * wx1;
        const int64_t y0 = x00 * wy0 + x10 * wy1;
        const int64_t y1 = x01 * wy0 + x11 * wy1;
        const int64_t z = y0 * wz0 + y1 * wz1;
        out[f] = (int)((z + (1ll << 17)) >> 18);
    }
}

static inline uint8_t top_material(int biome, int phase_q, int tag_q,
                                   int64_t wx, int64_t wz, uint64_t seed) {
    const int64_t h = morton::hbyte(wx >> 1, 0, wz >> 1, seed, SALT_MOSS);
    const int64_t p = (int64_t)(phase_q >> 2) + (int64_t)(tag_q >> 3);
    if (biome == 1) {                           // rocky: stone patches
        if (h < 48 + p) return layers::MAT_STONE;
        return layers::MAT_GRASS;
    }
    if (biome == 2) {                           // chalk: exposed chalk patches
        if (h < 40 + p) return layers::MAT_CHALK;
        return layers::MAT_GRASS;
    }
    if (biome == 3) {                           // mossy: dense moss cover
        if (h < 150 + p) return layers::MAT_MOSS;
        return layers::MAT_GRASS;
    }
    // meadow: grass with sparse moss patches
    if (h < 16 + (p >> 2)) return layers::MAT_MOSS;
    return layers::MAT_GRASS;
}

static inline uint8_t strata_material(int64_t wx, int64_t wy, int64_t wz,
                                      uint64_t seed, int strata_q, int biome,
                                      int tag_q) {
    const uint64_t h = morton::hash3(wx >> 4, wy >> 4, wz >> 4, seed,
                                     morton::SALT_STRATA);
    int threshold = 1 + (strata_q >> 7) + (tag_q >> 7);
    if (biome == 2) threshold += 2;
    else if (biome == 1) threshold -= 1;
    if (threshold < 0) threshold = 0;
    if (threshold > 7) threshold = 7;
    return (((h >> 32) & 7ull) < (uint64_t)threshold)
               ? layers::MAT_CHALK : layers::MAT_STONE;
}

// Relaxation contracts attributes toward the mean 128; expand back around the
// midpoint so region-graph variation stays visible in the voxel field.
static inline int spread_byte(int q, int k) {
    int v = 128 + (q - 128) * k;
    if (v < 0) v = 0;
    if (v > 255) v = 255;
    return v;
}

static inline int64_t elevation_offset(int elev_q) {
    return ((int64_t)elev_q - 128) * 32 / 128;   // -32..+31 voxels
}

static inline int64_t terrain_amplitude(int amp_q) {
    return 16 + ((int64_t)amp_q * 24) / 256;     // 16..39
}

static inline uint8_t eval_voxel(int64_t wx, int64_t wy, int64_t wz,
                                 uint64_t seed, uint32_t preset, int64_t sq,
                                 const int a[8]) {
    const int biome = spread_byte(a[A_BIOME], 3) >> 6;  // 0..3 terrain family
    const int elev_q = spread_byte(a[A_ELEV], 2);
    const int density_q = spread_byte(a[A_DENSITY], 2);
    const int strata_q = spread_byte(a[A_STRATA], 2);
    const int phase_q = spread_byte(a[A_PHASE], 2);
    const int amp_q = spread_byte(a[A_AMP], 2);
    const int aux_q = spread_byte(a[A_AUX], 2);
    const int tag_q = spread_byte(a[A_TAG], 2);
    const int64_t amp = terrain_amplitude(amp_q);
    int64_t gy = morton::ground_y(wx, wz, morton::SALT_H, amp, 6, seed, sq)
                 + elevation_offset(elev_q);

    if (preset == 0) {                           // hills
        // Regional density/aux bias adds a gentle high-frequency roughness.
        const int64_t rough =
            morton::value_noise2(wx, wz, 4, seed, SALT_ROUGH) - 128;
        const int64_t bias = ((int64_t)density_q - 128) +
                             ((int64_t)aux_q - 128);
        gy += (rough * bias) / 2048;
        if (wy > gy) return 0;
        if (wy == gy)
            return top_material(biome, phase_q, tag_q, wx, wz, seed);
        return strata_material(wx, wy, wz, seed, strata_q, biome, tag_q);
    }

    // caverns
    if (wy > gy) return 0;
    if (wy < gy - 1) {
        const int64_t n =
            morton::value_noise3(wx, wy, wz, 5, seed, morton::SALT_CAVE);
        int thr = 160 + (int)((sq * 64) / 1000) +
                  (((int)density_q - 128) * 64) / 128 +
                  (((int)aux_q - 128) * 32) / 128 +
                  (((int)phase_q - 128) * 16) / 128;
        if (thr < 40) thr = 40;
        if (thr > 240) thr = 240;
        if (n > thr) return 0;
    }
    if (wy == gy)
        return top_material(biome, phase_q, tag_q, wx, wz, seed);
    return strata_material(wx, wy, wz, seed, strata_q, biome, tag_q);
}

static inline bool generate_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t preset, int64_t sq,
                                  uint8_t out[layers::NV],
                                  uint32_t stats[4]) {
    stats[0] = stats[1] = stats[2] = stats[3] = 0;
    for (uint32_t i = 0; i < layers::NV; ++i) out[i] = 0;
    if (preset >= N_PRESETS) return false;

    // Replace the output layer every request so memory stays bounded.
    lnh_del_str_sync(S_OUT);
    lnh_del_str_sync(S_SCRATCH);

    // Build the deterministic local region graph + adjacency index.
    const int64_t rcx = floor_div(cx, REGION_CHUNKS);
    const int64_t rcy = floor_div(cy, REGION_CHUNKS);
    const int64_t rcz = floor_div(cz, REGION_CHUNKS);
    uint32_t n_regions = 0, n_edges = 0;
    if (!build_graph(rcx, rcy, rcz, seed, preset, n_regions, n_edges))
        return false;

    // Laplacian relaxation passes over the LNH adjacency graph.
    uint32_t updates = 0;
    for (uint32_t p = 0; p < RELAX_PASSES; ++p) {
        updates += relax_pass(S_REGIONS, S_RELAX, S_EDGES);
        if (!layers::copy_structure(S_RELAX, S_REGIONS)) return false;
        lnh_del_str_sync(S_RELAX);
    }
    stats[0] = n_regions;
    stats[1] = n_edges;
    stats[2] = updates;

    // Fetch the 2x2x2 surrounding region vertices for this chunk.
    const int64_t x0 = cx * 16, y0 = cy * 16, z0 = cz * 16;
    int64_t rx, ry, rz;
    int fx0, fy0, fz0;
    region_coord(x0, rx, fx0);
    region_coord(y0, ry, fy0);
    region_coord(z0, rz, fz0);
    uint8_t corners[8][8];
    for (int dx = 0; dx < 2; ++dx) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dz = 0; dz < 2; ++dz) {
                const uint64_t key =
                    region_key(rx + dx, ry + dy, rz + dz);
                if (!lnh_search(S_REGIONS, (uint128_t)key)) return false;
                const uint64_t v = lnh_core.result.value;
                const int ci = (dx << 2) | (dy << 1) | dz;
                for (int b = 0; b < 8; ++b)
                    corners[ci][b] = (uint8_t)((v >> (8 * b)) & 0xFFull);
            }
        }
    }

    const uint64_t base = morton::chunk_base(cx, cy, cz);
    for (int lx = 0; lx < 16; ++lx) {
        const int64_t wx = x0 + lx;
        const int fx = fx0 + lx;
        for (int ly = 0; ly < 16; ++ly) {
            const int64_t wy = y0 + ly;
            const int fy = fy0 + ly;
            for (int lz = 0; lz < 16; ++lz) {
                const int64_t wz = z0 + lz;
                const int fz = fz0 + lz;
                int a[8];
                interp_attrs(corners, fx, fy, fz, a);
                const uint8_t mat =
                    eval_voxel(wx, wy, wz, seed, preset, sq, a);
                if (!mat) continue;
                out[(lx << 8) | (ly << 4) | lz] = mat;
                const uint64_t key =
                    base | morton::interleave12((uint32_t)lx,
                                                (uint32_t)ly,
                                                (uint32_t)lz);
                lnh_ins_async(S_OUT, (uint128_t)key, mat);
            }
        }
    }
    lnh_sync();
    return true;
}

}  // namespace regions

#endif
