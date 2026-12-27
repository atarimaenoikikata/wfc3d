#ifndef WFC3D_COMMON_HXX_
#define WFC3D_COMMON_HXX_

#include <stdint.h>

namespace wfc3d {
static const int COORD_BIAS = 32768;  // chunk coordinate bias (16-bit field)

// Shared 60-bit Morton voxel key (mirrors wfc3d.morton.voxel_key):
//   key = spread20(wx + 2^19) | (spread20(wy + 2^19) << 1)
//       | (spread20(wz + 2^19) << 2)
// where spread20 places bit i of the 20-bit biased coordinate at key bit 3i.
static const int MORTON_BITS = 20;
static const int MORTON_BIAS = 1 << 19;

static inline uint64_t morton_spread20(uint64_t v) {
    v &= 0xFFFFFull;
    uint64_t r = 0;
    for (int i = 0; i < MORTON_BITS; ++i)
        r |= ((v >> i) & 1ull) << (3 * i);
    return r;
}

static inline uint64_t morton_voxel_key(int64_t wx, int64_t wy, int64_t wz) {
    const uint64_t ux = (uint64_t)(wx + MORTON_BIAS) & 0xFFFFFull;
    const uint64_t uy = (uint64_t)(wy + MORTON_BIAS) & 0xFFFFFull;
    const uint64_t uz = (uint64_t)(wz + MORTON_BIAS) & 0xFFFFFull;
    return morton_spread20(ux) | (morton_spread20(uy) << 1) |
           (morton_spread20(uz) << 2);
}
}

#endif
