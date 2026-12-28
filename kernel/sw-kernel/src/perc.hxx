#ifndef WFC3D_PERC_HXX_
#define WFC3D_PERC_HXX_

// ---------------------------------------------------------------------------
// C: percolation / connected-component cave terrain (Morton-format mode
// "percolation").  Deterministic per region with a halo for seam continuity.
//
// Contract with sw_kernel_main.cpp:
//   bool perc::generate_chunk(cx, cy, cz, seed, preset, solidity_q,
//                             out[layers::NV], stats[4]);
//
// * out is the 16^3 material array in renderer order
//   out[(lx << 8) | (ly << 4) | lz].
// * Return false on a hard failure; true on success.
// * stats[0..2] are free-form counters echoed to the host; stats[3] reserved.
// * Output voxel layer lives in structure 6 (layers::S_FINAL), scratch in
//   2..5/7.  The host clears structures 2..7 (layer_clear(0)) on world reset.
//
// Scaffold stub: replace with the real implementation.
// ---------------------------------------------------------------------------

#include "morton.hxx"

namespace perc {

static const uint64_t S_OUT = layers::S_FINAL;      // 6: output voxel layer
static const uint64_t S_SCRATCH = layers::S_SCRATCH; // 7: scratch

static const uint32_t N_PRESETS = 2;    // caverns, channels

static inline bool generate_chunk(int64_t cx, int64_t cy, int64_t cz,
                                  uint64_t seed, uint32_t preset, int64_t sq,
                                  uint8_t out[layers::NV],
                                  uint32_t stats[4]) {
    (void)cx; (void)cy; (void)cz; (void)seed; (void)preset; (void)sq;
    for (uint32_t i = 0; i < layers::NV; ++i) out[i] = 0;
    stats[0] = stats[1] = stats[2] = stats[3] = 0;
    return true;
}

}  // namespace perc

#endif
