#ifndef WFC3D_COMMON_STRUCT_H_
#define WFC3D_COMMON_STRUCT_H_

#include "common_defs.h"

// ---------------------------------------------------------------------------
// Wire structures shared by the host (Python) and the GPC software kernel.
// ---------------------------------------------------------------------------

// Composite key layout (96 significant bits out of the 100 that LNH uses):
//   bits  0..11  idx   cell index inside the chunk  (x*64 + y*8 + z)
//   bits 12..27  cz    chunk coordinate, biased by 32768
//   bits 28..43  cy    chunk coordinate, biased by 32768
//   bits 44..59  cx    chunk coordinate, biased by 32768
// `idx` is the least significant field, so all cells of a chunk form one
// contiguous key range: a single B+tree range walk exports a whole chunk.
RALIGNED_STRUCT(cell_Key,
    uint64_t idx = 0;
    uint64_t cz = 0;
    uint64_t cy = 0;
    uint64_t cx = 0;
)

// Value = domain of the cell: a 64-bit mask of still-allowed tiles.
// A collapsed cell has exactly one bit set, which is its tile id.
LALIGNED_STRUCT(cell_Value,
    uint64_t domain = 0;
)

#endif
