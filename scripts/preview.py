"""Host-side design harness: ASCII previews of fields and reference WFC runs."""
import sys
sys.path.insert(0, '.')
import argparse

import numpy as np

from wfc3d.tileset import get
from wfc3d import density as dn
from wfc3d import reference as rf

GLYPH = " .:-=+*#%@"


def build(ts, kind, nx=2, ny=2, nz=2, seed=3, max_attempts=8,
          biomes=False, **kw):
    fv = dn.field(kind, 0, 0, 0, nx, ny, nz, seed=seed, biomes=biomes, **kw)
    world, fails = {}, 0
    for cy in range(ny):
        for cx in range(nx):
            for cz in range(nz):
                s = (seed * 2654435761 + cx * 7 + cy * 13 + cz * 17) % (1 << 40)
                d = dn.chunk_density(fv, cx, cy, cz)
                tiles, _tol, _att = rf.run(ts, cx, cy, cz, s, world=world,
                                           density=d, max_attempts=max_attempts)
                if (tiles == rf.UNSET).any():
                    fails += 1
                    continue
                for i, t in enumerate(tiles):
                    world[(cx, cy, cz, i)] = 1 << int(t)
    return world, fails, fv


def occupancy(world, ts, nx=2, ny=2, nz=2):
    vol = np.zeros((nx * 16, ny * 16, nz * 16), np.uint8)
    for (cx, cy, cz, cell), d in world.items():
        t = d.bit_length() - 1
        x, y, z = rf.COORDS[cell]
        bits = ts.tiles[t].bits
        for v in range(8):
            if (bits >> v) & 1:
                vx, vy, vz = (v >> 2) & 1, (v >> 1) & 1, v & 1
                vol[cx * 16 + x * 2 + vx, cy * 16 + y * 2 + vy, cz * 16 + z * 2 + vz] = 1
    return vol


def depth(vol):
    d = vol.sum(axis=1)
    mx = max(1, int(d.max()))
    rows = []
    for z in range(d.shape[1] - 1, -1, -1):
        rows.append("".join(GLYPH[min(9, int(v / mx * 9 + 0.5))] for v in d[:, z]))
    return "\n".join(rows)


def slice_y(vol, y):
    y %= vol.shape[1]
    sl = vol[:, y, :]
    return "\n".join("".join("#" if v else "." for v in sl[:, z])
                     for z in range(sl.shape[1] - 1, -1, -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", nargs="?", default="caves")
    ap.add_argument("kind", nargs="?", default="caves")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--field-args", default="")
    ap.add_argument("--biomes", action="store_true",
                    help="blend regional biome variants of the density field")
    args = ap.parse_args()
    kw = {}
    for item in args.field_args.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            kw[k] = float(v)
    ts = get(args.preset)
    world, fails, fv = build(ts, args.kind, args.n, args.n, args.n,
                             seed=args.seed, biomes=args.biomes, **kw)
    vol = occupancy(world, ts, args.n, args.n, args.n)
    print(f"{args.preset}/{args.kind} fails={fails}/{args.n**3} "
          f"field={fv.mean():.2f} solid={vol.mean():.3f}")
    print("field (top-down, block depth):")
    print(depth((fv > 0.5).astype(np.uint8)))
    print("voxels (top-down, block depth):")
    print(depth(vol))
    for frac in (0.25, 0.5, 0.75):
        y = int(vol.shape[1] * frac)
        print(f"slice y={y}:")
        print(slice_y(vol, y))


if __name__ == "__main__":
    main()
