#ifndef WFC3D_EMIT_WFC_HXX_
#define WFC3D_EMIT_WFC_HXX_

#include "layers.hxx"
#include "wfc.hxx"

namespace layers {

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

}  // namespace layers

#endif
