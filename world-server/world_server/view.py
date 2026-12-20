"""Per-user view selection.

The view radius is measured in chunks and may be fractional.  A chunk belongs
to a view when the Euclidean distance between its coordinates and the camera
chunk is at most ``radius`` (a sphere, not a cube).  Chunks are returned
nearest-first so the scheduler generates the most visible ones first.
"""
from __future__ import annotations

import math


def chunks_in_view(center, radius: float) -> list[tuple[int, int, int]]:
    """All chunk coordinates within Euclidean distance ``radius``, nearest first."""
    cx, cy, cz = (int(v) for v in center)
    r = float(radius)
    if not math.isfinite(r) or r < 0:
        raise ValueError("view radius must be a finite non-negative number")
    limit = int(math.floor(r + 1e-9))
    r2 = r * r + 1e-9
    out: list[tuple[int, int, int, int]] = []
    for dx in range(-limit, limit + 1):
        dx2 = dx * dx
        for dy in range(-limit, limit + 1):
            dxy2 = dx2 + dy * dy
            if dxy2 > r2:
                continue
            for dz in range(-limit, limit + 1):
                d2 = dxy2 + dz * dz
                if d2 <= r2:
                    out.append((cx + dx, cy + dy, cz + dz, d2))
    out.sort(key=lambda item: (item[3], item[0], item[1], item[2]))
    return [(x, y, z) for x, y, z, _d2 in out]
