"""Per-user view selection.

The view radius and height are measured in chunks and may be fractional.  A
chunk belongs to a view when it lies inside a vertical cylinder around the
camera chunk: its horizontal (X/Z) distance is at most ``radius``, and its
vertical (Y) offset is at most ``height``.  Chunks are returned in scheduling
order: near the camera first, and when a look direction is known, chunks in
front of the camera before chunks behind it.
"""
from __future__ import annotations

import math


def normalize_forward(forward) -> tuple[float, float, float] | None:
    """Return a unit look vector, or ``None`` when absent/invalid/zero."""
    if not isinstance(forward, (list, tuple)) or len(forward) != 3:
        return None
    try:
        x, y, z = (float(v) for v in forward)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, z)):
        return None
    n = math.sqrt(x * x + y * y + z * z)
    if n <= 1e-9:
        return None
    return (x / n, y / n, z / n)


def chunks_in_view(center, radius: float, height: float,
                   forward=None) -> list[tuple[int, int, int]]:
    """All chunk coordinates inside the view cylinder, in priority order.

    Membership is horizontal distance ``sqrt(dx² + dz²) <= radius`` and
    vertical offset ``|dy| <= height``.  With a ``forward`` look vector,
    chunks in front of the camera are ranked ahead of equally distant chunks
    behind it while keeping very near chunks first; without one, ordering is
    nearest-first (then coordinates).
    """
    cx, cy, cz = (int(v) for v in center)
    r = float(radius)
    h = float(height)
    if not math.isfinite(r) or r < 0:
        raise ValueError("view radius must be a finite non-negative number")
    if not math.isfinite(h) or h < 0:
        raise ValueError("view height must be a finite non-negative number")
    fwd = normalize_forward(forward)
    limit = int(math.floor(r + 1e-9))
    height_limit = int(math.floor(h + 1e-9))
    r2 = r * r + 1e-9
    out: list[tuple[float, int, int, int, int]] = []
    for dx in range(-limit, limit + 1):
        dx2 = dx * dx
        for dz in range(-limit, limit + 1):
            h2 = dx2 + dz * dz
            if h2 > r2:
                continue
            for dy in range(-height_limit, height_limit + 1):
                if abs(dy) > h + 1e-9:
                    continue
                d2 = h2 + dy * dy
                priority = float(d2)
                if fwd is not None and d2 > 0:
                    d = math.sqrt(d2)
                    front = (dx * fwd[0] + dy * fwd[1] + dz * fwd[2]) / d
                    front = max(-1.0, min(1.0, front))
                    # Front (factor 0.5) ranks ahead of side (1.0) and
                    # behind (1.5) at similar distances.
                    priority = d * (1.0 - 0.5 * front)
                out.append((priority, d2, cx + dx, cy + dy, cz + dz))
    out.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    return [(x, y, z) for _priority, _d2, x, y, z in out]
