"""Validation of admin-supplied world settings."""
from __future__ import annotations

import math
from dataclasses import replace

from wfc3d import density as dn
from wfc3d import samples

from .config import (
    MAX_VIEW_HEIGHT, MAX_VIEW_RADIUS, WORLD_FORMATS, Config,
    csg_presets_for_mode_format, default_csg_preset_for, default_mode_for,
    field_forces_biomes, mode_uses_biomes, modes_for_format,
)

EDITABLE = (
    "format", "preset", "field", "canopy", "biomes", "mode", "seed", "solidity",
    "attempts", "csg_preset", "view_radius", "view_height", "memory_chunks",
    "lnh_chunks",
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

    new_format = patch.get("format", config.format)
    if "format" in patch:
        if not isinstance(new_format, str) or new_format not in WORLD_FORMATS:
            raise ValueError("format must be one of: " +
                             ", ".join(WORLD_FORMATS))
    format_changed = new_format != config.format

    allowed_modes = modes_for_format(new_format)
    if "mode" in patch:
        new_mode = patch["mode"]
        if not isinstance(new_mode, str) or new_mode not in allowed_modes:
            raise ValueError("mode must be one of: " +
                             ", ".join(allowed_modes))
    elif config.mode in allowed_modes:
        new_mode = config.mode
    else:
        new_mode = default_mode_for(new_format)

    allowed_presets = csg_presets_for_mode_format(new_mode, new_format)
    if not allowed_presets:
        # Modes without CSG presets (Morton hierarchical) ignore/hide it.
        new_csg = default_csg_preset_for(new_mode, new_format)
    elif "csg_preset" in patch:
        new_csg = patch["csg_preset"]
        if not isinstance(new_csg, str) or new_csg not in allowed_presets:
            raise ValueError(
                f"csg_preset for mode {new_mode} must be one of: " +
                ", ".join(allowed_presets))
    elif format_changed or config.csg_preset not in allowed_presets:
        new_csg = default_csg_preset_for(new_mode, new_format)
    else:
        new_csg = config.csg_preset

    if "biomes" in patch:
        if not isinstance(patch["biomes"], bool):
            raise ValueError("biomes must be a boolean")
        new_biomes = patch["biomes"]
    else:
        new_biomes = config.biomes
    if not mode_uses_biomes(new_format, new_mode):
        new_biomes = False

    updates = {
        "format": new_format,
        "mode": new_mode,
        "csg_preset": new_csg,
        "biomes": new_biomes,
    }
    for key, value in patch.items():
        if key in ("format", "mode", "csg_preset", "biomes"):
            continue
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
        elif key == "canopy":
            if not isinstance(value, bool):
                raise ValueError("canopy must be a boolean")
            updates[key] = value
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
        elif key in ("view_radius", "view_height"):
            maximum = MAX_VIEW_RADIUS if key == "view_radius" else MAX_VIEW_HEIGHT
            if not _is_number(value) or not (0.0 <= float(value) <= maximum):
                raise ValueError(
                    f"{key} must be a number in [0, {maximum:g}]")
            updates[key] = float(value)
        elif key in ("memory_chunks", "lnh_chunks"):
            if not _is_int(value) or not (1 <= value <= 10_000_000):
                raise ValueError(f"{key} must be an integer in [1, 10000000]")
            updates[key] = value

    if not mode_uses_biomes(new_format, new_mode):
        updates["biomes"] = False
    elif field_forces_biomes(updates.get("field", config.field)):
        updates["biomes"] = True

    try:
        return replace(config, **updates)
    except ValueError as exc:
        raise ValueError(str(exc)) from None
