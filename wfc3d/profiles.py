"""Kernel module profiles shared by the host and world-server.

Each profile is a separate prebuilt GPC kernel image containing only the
modules needed for a class of world generation.  The names and module sets
must stay in sync with kernel/sw-kernel/Makefile and kernel/include/module_defs.h.
"""
from __future__ import annotations

ABI_VERSION = 1

MODULE_BITS = {
    "wfc": 1 << 0,
    "canopy": 1 << 1,
    "layers": 1 << 2,
    "emit_wfc": 1 << 3,
    "emit_canopy": 1 << 4,
    "primitives": 1 << 5,
    "prune": 1 << 6,
    "morton": 1 << 7,
    "wfc_hier": 1 << 8,
    "graph": 1 << 9,
    "perc": 1 << 10,
    "regions": 1 << 11,
}

# ``full`` is the legacy all-in-one image.  The experimental graph-native
# modules live in their own minimal profiles so ``full`` stays within the
# 64 KB program RAM budget.
_LEGACY_MODULES = frozenset({
    "wfc", "canopy", "layers", "emit_wfc", "emit_canopy", "primitives",
    "prune", "morton", "wfc_hier",
})

PROFILE_MODULES = {
    "full": _LEGACY_MODULES,
    "wfc": frozenset({"wfc"}),
    "wfc_canopy": frozenset({"wfc", "canopy"}),
    "hier": frozenset({"wfc", "wfc_hier"}),
    "hybrid": frozenset({"wfc", "layers", "emit_wfc"}),
    "hybrid_canopy": frozenset(
        {"wfc", "canopy", "layers", "emit_wfc", "emit_canopy"}),
    "primitives": frozenset({"layers", "primitives"}),
    "primitives_canopy": frozenset(
        {"layers", "primitives", "canopy", "emit_canopy"}),
    "pruned": frozenset({"layers", "primitives", "prune"}),
    "pruned_canopy": frozenset(
        {"layers", "primitives", "prune", "canopy", "emit_canopy"}),
    "layers": frozenset({"layers"}),
    "morton": frozenset({"layers", "morton"}),
    "graph": frozenset({"layers", "morton", "graph"}),
    "percolation": frozenset({"layers", "morton", "perc"}),
    "regions": frozenset({"layers", "morton", "regions"}),
}

PROFILE_NAMES = tuple(PROFILE_MODULES)


def module_mask(profile: str) -> int:
    modules = PROFILE_MODULES[profile]
    return sum(MODULE_BITS[name] for name in modules)


def modules_from_mask(mask: int) -> frozenset[str]:
    return frozenset(name for name, bit in MODULE_BITS.items() if mask & bit)


def profile_for(mode: str, field: str, format: str = "chunks",
                canopy: bool = False, use_canopy: bool | None = None) -> str:
    """Return the minimal kernel profile for a world mode and density field.

    ``canopy`` (or the legacy ``field == "canopy"``) enables the canopy overlay
    module for the chunks modes.
    """
    if format not in ("chunks", "morton"):
        raise ValueError(f"unknown world format {format!r}")
    if mode == "hierarchical":
        return "hier"
    if format == "morton":
        if mode == "graph":
            return "graph"
        if mode == "percolation":
            return "percolation"
        if mode == "regions":
            return "regions"
        return "morton"
    use_canopy = bool(canopy) or bool(use_canopy) or field == "canopy"
    if mode == "wfc":
        return "wfc_canopy" if use_canopy else "wfc"
    if mode == "hybrid":
        return "hybrid_canopy" if use_canopy else "hybrid"
    if mode == "primitives":
        return "primitives_canopy" if use_canopy else "primitives"
    if mode == "pruned":
        return "pruned_canopy" if use_canopy else "pruned"
    raise ValueError(f"unknown world mode {mode!r}")
