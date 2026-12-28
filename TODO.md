# TODO

- **Graph-native Morton generators (A graph / C percolation / E regions).**
  Experimental Morton-format modes in `kernel/sw-kernel/src/{graph,perc,regions}.hxx`
  and `wfc3d/{graph_a,percolation,regions}.py`.  Chunk seams are not required
  to be bit-exact in the first pass; if any generator needs follow-up seam
  work, record the concrete limitation here.
  - A-minimal `graph` (`graph.hxx`): persistent region graph in LNH structs
    2..4 (nodes, directed adjacency index, octant spatial index) with a
    transient BFS frontier in 5 and visited set in 7, lazily generated per
    4x4x4-chunk region.  Cross-region features are limited to face portals and
    their bridge/tunnel edges; a chunk loads the ±1 region halo within a
    12-voxel margin, so output is deterministic/order-independent, but there is
    no global cross-region feature list and no bit-exact shared-face notion
    (voxel chunks partition space; adjacent face stats are informational).
  - **C percolation seams:** chunks inside one 2x2x2-chunk region (8^3 graph
    cells + 1-cell halo, 4^3-voxel cells) are bit-identical because every
    chunk rebuilds the same region graph/BFS. Across region boundaries the
    region-local BFS/open set differs, so cave faces can mismatch (measured
    adjacent-face occupancy diff ~0.46 for `caverns` and ~0.11 for `channels`
    on the sample pair in `scripts/check_percolation.py`); larger regions or
    a globally consistent component/seed scheme would be needed for exact
    cross-region seams.

- **Primitives high-altitude floating structures (hardware AND / LNH BFS
  pruning).** `garden`, `spires` and `crystals` currently build their elaborate
  upward-continuing floating sky structures (hashed 48×48×48 macro-cells,
  `BASE`/`TOP`/`CARVE`/`DETAIL`) with the same LNH CSG composition
  (OR/NOT/OR) as the rest of the presets; hardware AND composition and LNH BFS
  reachability pruning (`prune` module with floating-object seeds) are
  intentionally skipped for now. Consider adding a meaningful hardware AND CSG
  step and/or LNH BFS pruning later. Practical "infinite" bound: LNH keys encode
  chunk coordinates in 16 bits (~±524288 voxels); `caverns` goes downward
  without upward floating islands.  `pruned` now also continues infinitely
  upward via an erosion-protected ground trunk with hashed high-altitude
  branches and BFS-pruned detached islands, bounded by the same LNH coordinate
  range.
