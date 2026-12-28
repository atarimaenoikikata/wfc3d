#ifndef WFC3D_GRAPH_HXX_
#define WFC3D_GRAPH_HXX_

// ---------------------------------------------------------------------------
// A-minimal: persistent feature-graph terrain (Morton-format mode "graph").
//
// Contract with sw_kernel_main.cpp:
//   bool graph::generate_chunk(cx, cy, cz, seed, preset, solidity_q,
//                              out[layers::NV], stats[4]);
//
// * cx, cy, cz are 16^3 chunk coordinates; out is the 16^3 material array in
//   renderer order out[(lx << 8) | (ly << 4) | lz].
// * Return false on a hard failure (the handler then reports status 1);
//   true on success (status 0).
// * stats[0..2] are free-form counters echoed to the host (meta); stats[3]
//   is reserved.
// * The persistent region graph lives in LNH structures 2..5, the output
//   voxel layer in structure 6 (layers::S_FINAL), scratch in 7.  The host
//   clears structures 2..7 (layer_clear(0)) when the world settings change.
//
// Scaffold stub: replace with the real implementation.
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

static inline bool generate_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t preset, int64_t sq,
                                  uint8_t out[layers::NV],
                                  uint32_t stats[4]) {
    (void)cx; (void)cy; (void)cz; (void)seed; (void)preset; (void)sq;
    for (uint32_t i = 0; i < layers::NV; ++i) out[i] = 0;
    stats[0] = stats[1] = stats[2] = stats[3] = 0;
    return true;
}

}  // namespace graph

#endif
