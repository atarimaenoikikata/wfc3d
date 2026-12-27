"""Validation of admin-supplied world settings."""
from __future__ import annotations

import math
from dataclasses import replace

from wfc3d import density as dn
from wfc3d import samples

from wfc3d.layers import ALL_CSG_PRESETS, csg_presets_for_mode, default_csg_preset
from .config import MAX_VIEW_RADIUS, WORLD_MODES, Config

EDITABLE = (
    "preset", "field", "mode", "seed", "solidity", "attempts", "csg_preset",
    "view_radius", "memory_chunks", "lnh_chunks",
)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def apply_patch(config: Config, patch) -> Config:
    """Return a new Config with ``patch`` applied, validating every field."""
    if not isinstance(patch, dict):
        raise ValueError("settings must be an object")
    unknown = sorted(set(patch) - set(EDITABLE))
    if unknown:
        raise ValueError("unknown setting(s): " + ", ".join(unknown))

    new_mode = patch.get("mode", config.mode)
    if "mode" in patch:
        if not isinstance(new_mode, str) or new_mode not in WORLD_MODES:
            raise ValueError("mode must be one of: " + ", ".join(WORLD_MODES))

    updates = {}
    for key, value in patch.items():
        if key == "preset":
            if not isinstance(value, str) or value not in samples.SAMPLE_BUILDERS:
                raise ValueError("preset must be one of: " +
                                 ", ".join(sorted(samples.SAMPLE_BUILDERS)))
            updates[key] = value
        elif key == "field":
            if not isinstance(value, str) or value not in dn.FIELDS:
                raise ValueError("field must be one of: " +
                                 ", ".join(sorted(dn.FIELDS)))
            updates[key] = value
        elif key == "mode":
            updates[key] = new_mode
        elif key == "seed":
            if not _is_int(value) or not (0 <= value < 2 ** 64):
                raise ValueError("seed must be an integer in [0, 2^64)")
            updates[key] = value
        elif key == "solidity":
            if not _is_number(value) or not (0.0 <= float(value) <= 1.0):
                raise ValueError("solidity must be a number in [0, 1]")
            updates[key] = float(value)
        elif key == "attempts":
            if not _is_int(value) or not (1 <= value <= 32):
                raise ValueError("attempts must be an integer in [1, 32]")
            updates[key] = value
        elif key == "csg_preset":
            if not isinstance(value, str) or value not in ALL_CSG_PRESETS:
                raise ValueError("csg_preset must be one of: " +
                                 ", ".join(ALL_CSG_PRESETS))
            allowed = csg_presets_for_mode(new_mode)
            if value not in allowed:
                raise ValueError(
                    f"csg_preset for mode {new_mode} must be one of: " +
                    ", ".join(allowed))
            updates[key] = value
        elif key == "view_radius":
            if not _is_number(value) or not (
                    0.0 <= float(value) <= MAX_VIEW_RADIUS):
                raise ValueError(
                    f"view_radius must be a number in [0, {MAX_VIEW_RADIUS:g}]")
            updates[key] = float(value)
        elif key in ("memory_chunks", "lnh_chunks"):
            if not _is_int(value) or not (1 <= value <= 10_000_000):
                raise ValueError(f"{key} must be an integer in [1, 10000000]")
            updates[key] = value

    if ("mode" in updates and "csg_preset" not in updates and
            config.csg_preset not in csg_presets_for_mode(new_mode)):
        updates["csg_preset"] = default_csg_preset(new_mode)
    try:
        return replace(config, **updates)
    except ValueError as exc:
        raise ValueError(str(exc)) from None
