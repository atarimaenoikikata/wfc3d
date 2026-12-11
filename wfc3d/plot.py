"""Server-side previews of a generated region (works without WebGL).

The interactive view belongs to the browser (``render.py``); these helpers only
need NumPy and Matplotlib and are what the notebook shows when it is executed
headlessly (``jupyter nbconvert --execute``), where no WebGL context exists.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .world import CHUNK_VOX


def region_volume(world, coords):
    """Stack the voxels of ``coords`` into one volume (chunks must be a box).

    Returns ``(volume, origin)`` where ``origin`` is the world voxel coordinate
    of ``volume[0, 0, 0]``.
    """
    coords = [tuple(int(v) for v in c) for c in coords]
    lo = [min(c[i] for c in coords) for i in range(3)]
    hi = [max(c[i] for c in coords) for i in range(3)]
    size = [(hi[i] - lo[i] + 1) * CHUNK_VOX for i in range(3)]
    vol = np.zeros(size, dtype=np.uint8)
    for c in coords:
        off = [(c[i] - lo[i]) * CHUNK_VOX for i in range(3)]
        vol[off[0]:off[0] + CHUNK_VOX,
            off[1]:off[1] + CHUNK_VOX,
            off[2]:off[2] + CHUNK_VOX] = world.voxels(c)
    return vol, tuple(v * CHUNK_VOX for v in lo)


def colour_lut(palette: dict[int, tuple[int, int, int]]) -> np.ndarray:
    lut = np.zeros((256, 3), dtype=np.uint8)
    for idx, rgb in palette.items():
        lut[int(idx)] = rgb
    return lut


def orthoview(world, coords, *, axis: int = 1, index: int | None = None,
              title: str = ""):
    """Matplotlib figure with three orthogonal slices through the region."""
    import matplotlib.pyplot as plt

    vol, origin = region_volume(world, coords)
    lut = colour_lut(world.tileset.palette)
    img = lut[vol]                                  # (X, Y, Z, 3)
    if index is None:
        index = vol.shape[axis] // 2
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), facecolor="#0a0d12")
    for ax, (a, label) in zip(axes, ((2, "z-slice (x/y)"), (0, "x-slice (z/y)"),
                                     (1, "y-slice (x/z)"))):
        sl = np.take(img, index, axis=a)
        if a == 2:
            sl = sl.transpose(1, 0, 2)
        ax.imshow(sl, origin="lower", interpolation="nearest")
        ax.set_title(f"{label} @ {index + origin[a]}", color="#9fc4e8", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("#05070a")
    fig.suptitle(title or f"{len(coords)} chunks, {vol.shape[0]}³ voxels",
                 color="#dbe6f5", fontsize=10)
    fig.tight_layout()
    return fig


def fill_histogram(world, coords):
    """Occupied-voxel fraction per chunk: how well the density field is met."""
    out = {}
    for c in coords:
        v = world.voxels(c)
        out[tuple(int(i) for i in c)] = float((v != 0).mean())
    return out


def iso_render(world, coords, *, size: int = 420, yaw: float = -0.72,
               pitch: float = 0.55, zoom: float = 1.0, fog: float = 0.6,
               clip: float | None = None, clip_axis: int = 1):
    """Ray-cast an isometric-ish image of the region (NumPy only, no WebGL).

    This is what the notebook shows when it runs headlessly: a real 3-D looking
    picture with the same palette and face shading as the browser renderer.
    ``yaw``/``pitch`` rotate the camera, ``zoom`` scales the region into frame,
    ``clip`` (0..1) cuts the volume along ``clip_axis`` so that the interior
    (caves, tunnels) becomes visible.
    """
    vol, _origin = region_volume(world, coords)
    if clip is not None:
        vol = vol.copy()
        cut = int(round(vol.shape[clip_axis] * max(0.0, min(1.0, clip))))
        idx = [slice(None)] * 3
        idx[clip_axis] = slice(cut, None)
        vol[tuple(idx)] = 0
    lut = colour_lut(world.tileset.palette).astype(np.float64) / 255.0
    nx, ny, nz = vol.shape
    solid = vol != 0
    sky = np.array([0.043, 0.055, 0.075])

    dir_v = np.array([np.cos(pitch) * np.cos(yaw), np.sin(pitch),
                      np.cos(pitch) * np.sin(yaw)])
    dir_v /= np.linalg.norm(dir_v)
    up_ref = np.array([0.0, 1.0, 0.0])
    right = np.cross(dir_v, up_ref)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, dir_v)

    centre = np.array([nx, ny, nz], dtype=np.float64) * 0.5
    radius = float(np.linalg.norm([nx, ny, nz])) * 0.5
    span = radius / max(zoom, 1e-3)
    grid = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    uu, vv = np.meshgrid(grid, -grid)
    origin = (centre + uu[..., None] * span * right + vv[..., None] * span * up
              - dir_v * (radius * 1.8))

    img = np.broadcast_to(sky, (size, size, 3)).copy()
    step = 0.45
    n_steps = int(3.6 * radius / step) + 4
    hit = np.zeros((size, size), dtype=bool)
    pos = origin
    travel = 0.0
    for _ in range(n_steps):
        idx = np.floor(pos).astype(np.int32)
        inside = ((idx >= 0).all(axis=-1) & (idx < np.array([nx, ny, nz])).all(axis=-1))
        if inside.any():
            ys, xs = np.nonzero(inside)
            ix, iy, iz = idx[ys, xs, 0], idx[ys, xs, 1], idx[ys, xs, 2]
            mat = vol[ix, iy, iz]
            new = (mat > 0) & ~hit[ys, xs]
            if new.any():
                ys, xs, ix, iy, iz, mat = ys[new], xs[new], ix[new], iy[new], iz[new], mat[new]
                # face shading from the first empty neighbour along each axis
                shade = np.full(ys.shape, 0.74)
                for axis, (component, sh) in enumerate(((dir_v[0], 0.88),
                                                        (dir_v[1], 1.06),
                                                        (dir_v[2], 0.66))):
                    nb = [ix.copy(), iy.copy(), iz.copy()]
                    nb[axis] += 1 if component > 0 else -1
                    ok = (nb[axis] >= 0) & (nb[axis] < vol.shape[axis])
                    empty = np.ones(ys.shape, dtype=bool)
                    empty[ok] = ~solid[nb[0][ok], nb[1][ok], nb[2][ok]]
                    shade = np.where(empty, sh, shade)
                base = lut[mat]
                f = np.clip(travel / (3.6 * radius * max(fog, 1e-3)), 0.0, 1.0)
                col = base * shade[:, None] * (1.0 - 0.7 * f) + sky * (0.7 * f)
                img[ys, xs] = np.clip(col, 0.0, 1.0)
                hit[ys, xs] = True
        if hit.all():
            break
        pos = pos + dir_v * step
        travel += step
    return img


def iso_figure(world, coords, *, title: str = "", **kw):
    import matplotlib.pyplot as plt

    img = iso_render(world, coords, **kw)
    fig, ax = plt.subplots(figsize=(6.6, 6.6), facecolor="#0a0d12")
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#0a0d12")
    if title:
        ax.set_title(title, color="#9fc4e8", fontsize=10)
    fig.tight_layout()
    return fig
