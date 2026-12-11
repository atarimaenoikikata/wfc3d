"""Dump a ``WorldView`` state the way ipywidgets ships it to the browser.

    python scripts/dump_widget_state.py > /tmp/wstate.json
    node scripts/check_wire.js /tmp/wstate.json

Needs no GPC: a synthetic world stands in for the real one, because the thing
under test is the *wire format* (Dict[str, memoryview] -> DataView in JS), not
the voxels.  Pass ``--gpc`` to dump the real thing instead (requires a free
device; a live notebook kernel holds ``/dev/gpc0``).
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ipywidgets.widgets.widget import _remove_buffers  # noqa: E402

from wfc3d.render import WorldView  # noqa: E402


class _Tileset:
    n = 2
    palette = {0: (0, 0, 0), 1: (96, 128, 64), 2: (120, 90, 70)}


class _Chunk:
    def __init__(self, coords, payload):
        self.coords = coords
        self._payload = payload


class _FakeWorld:
    """Just enough of :class:`wfc3d.world.World` for the widget."""

    def __init__(self, rng):
        self.tileset = _Tileset()
        self.rng = rng
        self.stats = {"generated": 0, "reused": 0, "evicted": 0, "lookups": 0}

    def generate(self, coords):
        self.stats["generated"] += 1
        return _Chunk(coords, self.payload(coords))

    def payload(self, coords):
        # A recognisable pattern: half solid (material 1), half striped.
        a = np.zeros(16 * 16 * 16, np.uint8)
        a[: 2048] = 1
        a[2048::3] = 2
        a[(sum(coords) % 7)] = 0
        return a.tobytes()


def main() -> None:
    rng = np.random.default_rng(0)
    if "--gpc" in sys.argv:
        from wfc3d.gpc import Kernel
        from wfc3d.tileset import get as get_tileset
        from wfc3d.world import World

        ts = get_tileset("caves")
        k = Kernel(ROOT / "kernel")
        k.build()
        k.load()
        try:
            k.init_tileset(ts)
            world = World(k, ts, seed=11, max_chunks=64)
            view = WorldView(world, radius=1, height=420)
            _dump(view, world)
        finally:
            k.close()
    else:
        world = _FakeWorld(rng)
        view = WorldView(world, radius=1, height=420)
        _dump(view, world)


def _dump(view, world) -> None:
    state, paths, bufs = _remove_buffers(view.get_state())
    json.dump({"state": state, "paths": paths,
               "buffers": [base64.b64encode(bytes(b)).decode("ascii") for b in bufs]},
              sys.stdout)
    print(file=sys.stderr)
    print(f"dumped {len(paths)} chunk buffers, recenter={view.recenter!r}", file=sys.stderr)
    view.center()
    print(f"after center(): recenter={view.recenter!r}", file=sys.stderr)


if __name__ == "__main__":
    main()
