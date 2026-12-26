#ifndef WFC3D_EMIT_CANOPY_HXX_
#define WFC3D_EMIT_CANOPY_HXX_

#include "layers.hxx"
#include "canopy.hxx"

namespace layers {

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

}  // namespace layers

#endif
