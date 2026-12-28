"""Registry of the experimental graph-native Morton-format modes.

Each module in ``GENERATOR_MODULES`` exposes ``MODE``, ``PRESETS``,
``DEFAULT_PRESET`` and a ``World`` class compatible with the world-server
``GpcGenerator`` (see the module docstrings for the full contract).
"""
from __future__ import annotations

from . import graph_a, percolation, regions

GENERATOR_MODULES = {
    module.MODE: module
    for module in (graph_a, percolation, regions)
}

MORTON_MODES = tuple(GENERATOR_MODULES)


def is_generated_mode(mode: str) -> bool:
    return mode in GENERATOR_MODULES


def presets_for_mode(mode: str) -> tuple[str, ...]:
    module = GENERATOR_MODULES.get(mode)
    return tuple(module.PRESETS) if module is not None else ()


def default_preset(mode: str) -> str:
    module = GENERATOR_MODULES.get(mode)
    if module is None:
        raise ValueError(f"unknown graph mode {mode!r}")
    return str(module.DEFAULT_PRESET)


def make_world(kernel, *, mode: str, seed: int = 1,
               preset: str | None = None, solidity: float = 0.3):
    module = GENERATOR_MODULES.get(mode)
    if module is None:
        raise ValueError(f"unknown graph mode {mode!r}")
    return module.World(kernel, seed=seed, mode=mode, preset=preset,
                        solidity=solidity)
