#ifndef WFC3D_MODULE_DEFS_H_
#define WFC3D_MODULE_DEFS_H_

// Kernel ABI version and module bitmask returned by the kernel_info handler.
// Keep in sync with wfc3d/profiles.py.
#define WFC3D_ABI_VERSION 1u

#define WFC3D_MOD_WFC         (1u << 0)
#define WFC3D_MOD_CANOPY      (1u << 1)
#define WFC3D_MOD_LAYERS      (1u << 2)
#define WFC3D_MOD_EMIT_WFC    (1u << 3)
#define WFC3D_MOD_EMIT_CANOPY (1u << 4)
#define WFC3D_MOD_PRIMITIVES  (1u << 5)
#define WFC3D_MOD_PRUNE       (1u << 6)
#define WFC3D_MOD_MORTON      (1u << 7)
#define WFC3D_MOD_WFC_HIER    (1u << 8)
#define WFC3D_MOD_GRAPH       (1u << 9)
#define WFC3D_MOD_PERC        (1u << 10)
#define WFC3D_MOD_REGIONS     (1u << 11)

#endif
