"""End-to-end check of the GPC kernel: tileset, chunks, agreement, seams."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d.gpc import Kernel
from wfc3d.tileset import get as get_tileset
from wfc3d import canopy, reference
from wfc3d.world import World, chunks_around, chunk_seed


def main():
    preset = sys.argv[1] if len(sys.argv) > 1 else "caves"
    field = sys.argv[2] if len(sys.argv) > 2 else "uniform"
    radius = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7

    ts = get_tileset(preset)
    print(f"tileset {preset}: {ts.n} tiles", flush=True)
    k = Kernel(ROOT / "kernel")
    k.build()
    k.load()
    try:
        k.init_tileset(ts)
        world = World(k, ts, seed=seed, field=field, max_chunks=1000)
        coords = chunks_around((0, 0, 0), radius)
        t0 = time.perf_counter()
        world.generate_region(coords)
        dt = time.perf_counter() - t0
        n = len(coords)
        print(f"{n} chunks in {dt*1e3:.0f} ms ({dt/n*1e3:.1f} ms/chunk)", flush=True)
        print("stats:", world.stats, flush=True)

        # 1. strict adjacency inside every chunk
        bad = sum(len(reference.check_chunk(ts, c.tiles)) for c in world._chunks.values())
        # 2. seams: mismatching voxels on shared faces (informational: a 64-tile
        #    set cannot be triple-closed, so a few seam voxels may differ)
        seams = sum(sum(world.seam_report(c.coords).values()) for c in world._chunks.values())
        print(f"violations inside chunks: {bad}, mismatched seam voxels: {seams}", flush=True)
        # 3. bit-exact agreement with the CPU reference for one fresh chunk
        c = coords[0]
        stored = {k2: v for k2, v in _world_cells(world) if k2[:3] != c}
        res = k.generate_chunk(*c, chunk_seed(seed, *c), world.density(c), attempts=3)
        ref, tol, attempt = reference.run(ts, *c, chunk_seed(seed, *c),
                                          world=stored, density=world.density(c),
                                          max_attempts=3)
        same = bool(np.array_equal(res.tiles, ref))
        print(f"GPC vs NumPy reference for chunk {c}: identical={same} "
              f"(GPC tol={res.tolerance}/{res.attempts} attempts, "
              f"reference tol={tol}/{attempt})", flush=True)
        # 4. bit-exact agreement for canopy_mask (including negative coords)
        canopy_ok = True
        for cc in ((0, 0, 0), (-1, 1, -2), (2, 0, 3)):
            got = k.canopy_mask(*cc, seed)
            exp = canopy.pack_mask(canopy.compute_codes(*cc, seed))
            if not np.array_equal(got, exp):
                print(f"canopy_mask MISMATCH for {cc}", flush=True)
                canopy_ok = False
        print(f"GPC vs NumPy canopy_mask: identical={canopy_ok}", flush=True)
        print("lnh cells:", world.lnh_cells(), flush=True)
        print(f"stats: {world.stats}", flush=True)
        return 0 if (bad == 0 and same and canopy_ok) else 1
    finally:
        k.close()


def _world_cells(world):
    for chunk in world._chunks.values():
        cx, cy, cz = chunk.coords
        for i, t in enumerate(chunk.tiles):
            yield (cx, cy, cz, i), 1 << int(t)


if __name__ == "__main__":
    sys.exit(main())
