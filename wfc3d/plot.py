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
    env = getattr(getattr(world, "tileset", None), "env", None) or {}
    sky = np.array(env.get("sky", [0.043, 0.055, 0.075]), dtype=np.float64)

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


def perspective_render(world, coords, *, eye=(8.0, 10.0, 8.0), yaw: float = 0.0,
                       pitch: float = 0.05, size=(640, 360), fov: float = 75.0,
                       fog_color=None, sky_top=None, sky_bottom=None,
                       fog_near=None, fog_far=None, fog_strength: float = 0.85,
                       mist_height=None, mist_strength=None,
                       ambient: float = 0.58):
    """First-person ray-cast preview of the region (NumPy only, no WebGL).

    Uses the tileset's ``env`` atmosphere (sky, fog, ground mist) so the
    headless notebook output resembles the browser renderer.  ``eye`` is in
    world voxel coordinates; ``yaw``/``pitch`` are radians.
    """
    vol, origin = region_volume(world, coords)
    lut = colour_lut(world.tileset.palette).astype(np.float64) / 255.0
    nx, ny, nz = vol.shape
    solid = vol != 0
    env = getattr(world.tileset, "env", None) or {}
    sky = np.array(env.get("sky", [0.16, 0.21, 0.29]), dtype=np.float64)
    sky_top = np.array(sky if sky_top is None else sky_top, dtype=np.float64)
    sky_bottom = np.array(env.get("fogColor", sky) if sky_bottom is None else sky_bottom,
                          dtype=np.float64)
    fog_color = np.array(env.get("fogColor", sky) if fog_color is None else fog_color,
                         dtype=np.float64)
    fog_near = float(env.get("fogNear", 70.0) if fog_near is None else fog_near)
    fog_far = float(env.get("fogFar", 240.0) if fog_far is None else fog_far)
    mist_height = float(env.get("mistHeight", 18.0) if mist_height is None else mist_height)
    mist_strength = float(env.get("mistStrength", 0.0) if mist_strength is None else mist_strength)

    W, H = int(size[0]), int(size[1])
    aspect = W / H
    f = 1.0 / np.tan(np.radians(fov) / 2.0)
    fwd = np.array([np.cos(pitch) * np.cos(yaw), np.sin(pitch),
                    np.cos(pitch) * np.sin(yaw)], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    eye = np.asarray(eye, dtype=np.float64)

    xs = (np.arange(W) + 0.5) / W * 2.0 - 1.0
    ys = 1.0 - (np.arange(H) + 0.5) / H * 2.0
    uu, vv = np.meshgrid(xs, ys)
    rd = (fwd[None, None, :]
          + (uu / aspect * f)[..., None] * right[None, None, :]
          + (vv * f)[..., None] * up[None, None, :])
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)

    tsky = np.clip(rd[..., 1] * 0.5 + 0.5, 0.0, 1.0)
    img = (sky_bottom[None, None, :] * (1.0 - tsky[..., None])
           + sky_top[None, None, :] * tsky[..., None])
    hit = np.zeros((H, W), dtype=bool)
    step = 0.35
    max_dist = fog_far * 1.4
    nsteps = int(max_dist / step) + 2
    dist = np.zeros((H, W), dtype=np.float64)
    limit = np.array([nx, ny, nz], dtype=np.int32)
    origin_a = np.asarray(origin, dtype=np.int32)
    for _ in range(nsteps):
        pos = eye[None, None, :] + rd * (dist[..., None] + step)
        idx = np.floor(pos).astype(np.int32)
        rel = idx - origin_a
        inside = ((rel >= 0).all(axis=-1) & (rel < limit).all(axis=-1)
                  & ~hit & (dist < max_dist))
        if inside.any():
            yy, xx = np.nonzero(inside)
            ix, iy, iz = rel[yy, xx, 0], rel[yy, xx, 1], rel[yy, xx, 2]
            mat = vol[ix, iy, iz]
            new = mat > 0
            if new.any():
                yy, xx = yy[new], xx[new]
                ix, iy, iz, mat = ix[new], iy[new], iz[new], mat[new]
                d = rd[yy, xx]
                shade = np.full(yy.shape, ambient * 0.9)
                for axis, (comp, sh) in enumerate(((d[:, 0], 0.78),
                                                    (d[:, 1], 1.0),
                                                    (d[:, 2], 0.64))):
                    nb = [ix.copy(), iy.copy(), iz.copy()]
                    nb[axis] += np.where(comp > 0, 1, -1)
                    ok = (nb[axis] >= 0) & (nb[axis] < vol.shape[axis])
                    empty = np.ones(yy.shape, dtype=bool)
                    empty[ok] = ~solid[nb[0][ok], nb[1][ok], nb[2][ok]]
                    shade = np.where(empty, sh * (0.75 + 0.25 * np.maximum(0, comp)), shade)
                base = lut[mat]
                dd = dist[yy, xx] + step
                fdist = np.clip((dd - fog_near) / max(fog_far - fog_near, 1e-3), 0.0, 1.0)
                fdist = fdist * fdist * (3.0 - 2.0 * fdist) * fog_strength
                wy = pos[yy, xx, 1]
                fmist = np.exp(-np.maximum(wy, 0.0) / max(mist_height, 1e-3)) * mist_strength
                ff = np.clip(np.maximum(fdist, fmist), 0.0, 1.0)
                col = base * shade[:, None]
                col = col * (1.0 - ff[:, None]) + fog_color[None, :] * ff[:, None]
                img[yy, xx] = np.clip(col, 0.0, 1.0)
                hit[yy, xx] = True
        dist += step
        if hit.all():
            break
    return img


def perspective_figure(world, coords, *, title: str = "", **kw):
    import matplotlib.pyplot as plt

    img = perspective_render(world, coords, **kw)
    fig, ax = plt.subplots(figsize=(8.4, 4.7), facecolor="#0a0d12")
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#0a0d12")
    if title:
        ax.set_title(title, color="#9fc4e8", fontsize=10)
    fig.tight_layout()
    return fig
