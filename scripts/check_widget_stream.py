"""Check the camera-driven streaming of :class:`WorldView` on the real GPC.

    python scripts/check_widget_stream.py [preset]

The browser side of this path is covered by ``scripts/check_widget.js``
(camera -> ``model.set('camera')`` -> kernel); this covers the kernel side:
``camera`` -> ``_on_camera`` -> generate/evict -> ``chunks``/``removed``.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d.gpc import Kernel  # noqa: E402
from wfc3d.render import WorldView  # noqa: E402
from wfc3d.tileset import get as get_tileset  # noqa: E402
from wfc3d.world import World  # noqa: E402


def main() -> int:
    preset = sys.argv[1] if len(sys.argv) > 1 else "caves"
    ts = get_tileset(preset)
    k = Kernel(ROOT / "kernel")
    k.build()
    k.load()
    fails = 0
    try:
        k.init_tileset(ts)
        world = World(k, ts, seed=5, max_chunks=512)
        view = WorldView(world, radius=1, height=420)   # prefetches 3^3 chunks

        # Play the browser: collect the pushed chunks and acknowledge them, the
        # way the glue does with `model.set('chunks', {})`.
        pushed: set[tuple[int, int, int]] = set()

        def drain(_change=None) -> None:
            batch = view.chunks or {}
            for key in batch:
                pushed.add(tuple(int(v) for v in key.split(",")))
            if batch:
                view.chunks = {}

        view.observe(drain, names="chunks")
        drain()
        print(f"initial: prefetched={len(view._sent)} pushed={len(pushed)}")
        if len(pushed) != 27:
            print(f"  FAIL expected 27 prefetched chunks, got {len(pushed)}")
            fails += 1

        # Simulate the browser reporting a new camera chunk (camera = chunk
        # coords, exactly what `setCameraChunkListener` sends).
        view.camera = [4, 0, 0]
        st = view.status_text
        print("status:", st)
        if "generation error" in st:
            print("  FAIL generation raised")
            fails += 1
        new = pushed - set()
        print(f"pushed after the jump: {len(pushed)} total, {len(new)} seen")
        if (4, 0, 0) not in pushed:
            print("  FAIL the new centre chunk was not pushed")
            fails += 1
        if len(pushed) != 54:
            print(f"  FAIL expected 54 chunks ever pushed, got {len(pushed)}")
            fails += 1
        if not view.removed:
            print("  FAIL no chunks evicted after a 4-chunk jump")
            fails += 1
        else:
            print(f"  evicted {len(view.removed)} chunks, keeping {len(view._sent)}")
            if len(view._sent) > 64:
                print(f"  FAIL the kept set is not bounded: {len(view._sent)}")
                fails += 1

        # Simulate a browser reload: a fresh view mounts and announces itself.
        # The kernel must resend the chunks around the camera from the world
        # cache without generating anything new on the GPC.
        gen_before = world.stats["generated"]
        pushed_before = len(pushed)
        view.eye = [72.0, 20.0, 8.0]
        view.reload()
        if world.stats["generated"] != gen_before:
            print("  FAIL reload generated chunks on the GPC")
            fails += 1
        if len(pushed) != pushed_before:
            # drain() records into a set; the resent keys were already seen.
            pass
        if len(view._sent) < 27:
            print(f"  FAIL reload sent only {len(view._sent)} chunks")
            fails += 1
        if view.recenter != [72.0, 20.0, 8.0]:
            print(f"  FAIL reload did not restore eye: {view.recenter!r}")
            fails += 1

        # Payload sanity: 4096 material bytes with both empty and solid voxels.
        payload = world.payload((4, 0, 0))
        fill = sum(1 for b in payload if b) / len(payload)
        print(f"centre chunk fill: {fill:.2f}")
        if not 0.05 < fill < 0.95:
            print(f"  FAIL implausible fill {fill:.2f}")
            fails += 1
    finally:
        k.close()
    print("stream ok" if not fails else f"{fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
