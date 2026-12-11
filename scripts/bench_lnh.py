"""LNH micro-benchmark: run on the TeraCloud workspace (needs a free GPC)."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wfc3d.gpc import Kernel

k = Kernel(Path(__file__).resolve().parents[1] / "kernel")
k.build()
k.load()
try:
    for n, mode, name in [
        (2000, 0, "insert 2000 unique"),
        (2000, 1, "search 2000"),
        (2000, 2, "overwrite 2000"),
        (4000, 3, "insert+search 4000"),
    ]:
        t0 = time.perf_counter()
        cycles, count, lastval = k.bench(n, mode)
        dt = time.perf_counter() - t0
        print(f"{name:22s} cycles={cycles:>10d} ({cycles/n:8.1f}/op) "
              f"card_time={dt*1e6:8.0f}us records={count} last={lastval}")
finally:
    k.close()
