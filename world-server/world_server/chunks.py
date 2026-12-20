"""Tile -> voxel conversion, matching ``wfc3d.world.World._raw_voxels``."""
from __future__ import annotations

import numpy as np

CH = 8
VOX = 2
CHUNK_VOX = CH * VOX


def tiles_to_voxels(tiles: bytes, materials: np.ndarray) -> bytes:
    arr = np.frombuffer(tiles, dtype=np.uint8)
    if arr.size != CH ** 3:
        raise ValueError(f"expected {CH ** 3} tile ids, got {arr.size}")
    mats = materials[arr]                                      # (512, 8)
    vox = (mats.reshape(CH, CH, CH, VOX, VOX, VOX)
               .transpose(0, 3, 1, 4, 2, 5)
               .reshape(CHUNK_VOX, CHUNK_VOX, CHUNK_VOX))
    return np.ascontiguousarray(vox).tobytes()
