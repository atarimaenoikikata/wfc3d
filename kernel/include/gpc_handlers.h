#ifndef WFC3D_GPC_HANDLERS_H_
#define WFC3D_GPC_HANDLERS_H_

#include "common_defs.h"

// Handler ids are the line numbers of these declarations (see DECLARE_EVENT_HANDLER).

// Trivial round trip: checks the host <-> GPC message queues.
DECLARE_EVENT_HANDLER(ping);

// Upload the tileset (face compatibility masks + weights) and clear the world.
DECLARE_EVENT_HANDLER(init_tileset);

// Generate one chunk, store it in LNH and return its 512 tile ids.
DECLARE_EVENT_HANDLER(generate_chunk);

// Read a chunk back from LNH (re-visits and seam verification).
DECLARE_EVENT_HANDLER(get_chunk);

// Remove a chunk from LNH (world eviction).
DECLARE_EVENT_HANDLER(delete_chunk);

// Number of stored cells / tiles / weight bands.
DECLARE_EVENT_HANDLER(world_stats);

// Debug: LNH micro-benchmark.
DECLARE_EVENT_HANDLER(bench_lnh);

// Debug: seam-constrained initial domains of one chunk (host-side check).
DECLARE_EVENT_HANDLER(seam_domains);

// Generate deterministic 3D canopy arch/trunk overlay for one chunk (128 words, 2 bits/voxel).
DECLARE_EVENT_HANDLER(canopy_mask);

// Sparse LNH voxel layers (structures 2..7): emit, load, CSG, extract, clear.
DECLARE_EVENT_HANDLER(layer_emit_wfc);
DECLARE_EVENT_HANDLER(layer_emit_canopy);
DECLARE_EVENT_HANDLER(layer_emit_primitives);
DECLARE_EVENT_HANDLER(layer_load);
DECLARE_EVENT_HANDLER(layer_csg);
DECLARE_EVENT_HANDLER(layer_prune);
DECLARE_EVENT_HANDLER(layer_extract);
DECLARE_EVENT_HANDLER(layer_clear);
DECLARE_EVENT_HANDLER(layer_stats);

// Kernel ABI version and compiled module bitmask.
DECLARE_EVENT_HANDLER(kernel_info);

// Synthetic pruned-mode candidate geometry (lattice/roots/coral/ruins).
DECLARE_EVENT_HANDLER(layer_emit_pruned);

// Morton-format world generation (structures 2..7, 60-bit Morton keys).
DECLARE_EVENT_HANDLER(morton_emit_chunk);
DECLARE_EVENT_HANDLER(morton_extract_chunk);
DECLARE_EVENT_HANDLER(morton_generate_chunk);

// Hierarchical WFC (macro 4x4x4 + fine 2x2x2, Morton keys in struct 1).
DECLARE_EVENT_HANDLER(init_macro_tileset);
DECLARE_EVENT_HANDLER(generate_hier_chunk);

// Graph-native Morton-format terrain generators (experimental).
DECLARE_EVENT_HANDLER(graph_generate_chunk);
DECLARE_EVENT_HANDLER(perc_generate_chunk);
DECLARE_EVENT_HANDLER(regions_generate_chunk);

#endif
