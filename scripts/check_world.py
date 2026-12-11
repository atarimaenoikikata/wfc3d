"""Generate a small block of chunks on the GPC and report timing/seams/fill."""
import sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d.gpc import Kernel
from wfc3d.tileset import get as get_tileset
from wfc3d.world import World, chunks_around
from wfc3d import reference


def main():
    preset = sys.argv[1] if len(sys.argv) > 1 else "caves"
    radius = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    ts = get_tileset(preset)
    k = Kernel(ROOT / "kernel")
    k.build()
    k.load()
    try:
        k.init_tileset(ts)
        world = World(k, ts, seed=seed, max_chunks=2000)
        coords = chunks_around((0, 0, 0), radius)
        t0 = time.perf_counter()
        world.generate_region(coords)
        dt = time.perf_counter() - t0
        n = len(coords)
        print(f"{n} chunks in {dt*1e3:.0f} ms ({dt/n*1e3:.1f} ms/chunk), "
              f"lookups={world.stats['lookups']} steps={world.stats['steps']}", flush=True)
        air = ts.tiles.index(next(t for t in ts.tiles if t.name == "air"))
        frac = np.mean([ (c.tiles == air).mean() for c in world._chunks.values() ])
        print(f"air fraction: {frac:.3f}", flush=True)
        bad_in = 0
        bad_seam = 0
        for c in world._chunks.values():
            bad_in += len(reference.check_chunk(ts, c.tiles))
            for (axis, sign), cnt in world.seam_report(c.coords).items():
                bad_seam += cnt
        print(f"violations inside chunks: {bad_in}, across seams: {bad_seam}", flush=True)
        print("lnh cells:", world.lnh_cells(), "chunks:", len(world._chunks), flush=True)
        # material histogram
        for i, t in enumerate(ts.tiles):
            print(f"  {t.name:12s} {np.mean([ (c.tiles==i).mean() for c in world._chunks.values()]):.3f}")
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    sys.exit(main())
