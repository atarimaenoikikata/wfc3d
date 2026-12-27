"""Reference (CPU, NumPy) implementation of exactly the WFC the GPC runs.

Why it exists:

* it is a *bit-exact mirror* of the kernel (same RNG, same MRV tie-break with a
  random draw, same propagation fixpoint, same density-bucket prior, same retry
  ladder), so a chunk produced by the accelerator can be verified cell by cell;
* it lets the presets and the density fields be tuned without occupying the GPC;
* it validates the accelerator output against the adjacency constraints.

Anything changed in ``kernel/sw-kernel/src/wfc.hxx`` must change here too.
"""
from __future__ import annotations

import numpy as np

from .tileset import Tileset

CH = 8
NC = CH * CH * CH
DIRS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
M64 = (1 << 64) - 1
FAILED = np.full(NC, 255, dtype=np.uint8)     # "no consistent fill" marker
UNSET = 255
MAX_TOL = 4                                   # seam tolerance ladder cap (4 = ignore)

COORDS = [(i >> 6, (i >> 3) & 7, i & 7) for i in range(NC)]
NEIGHBOUR = [
    [(x + dx) * 64 + (y + dy) * 8 + (z + dz)
     if 0 <= x + dx < CH and 0 <= y + dy < CH and 0 <= z + dz < CH else -1
     for dx, dy, dz in DIRS]
    for (x, y, z) in COORDS]


def idx_of(x: int, y: int, z: int) -> int:
    return (x << 6) | (y << 3) | z


class Rng:
    """Bit-exact copy of the kernel generator (64-bit LCG)."""

    __slots__ = ("state",)

    def __init__(self, seed: int):
        self.state = (seed * 6364136223846793005 + 1442695040888963407) & M64

    def next(self) -> int:
        self.state = (6364136223846793005 * self.state + 1442695040888963407) & M64
        return self.state >> 17


def allowed_mask(compat_row: np.ndarray, domain: int) -> int:
    m, d = 0, domain
    while d:
        t = (d & -d).bit_length() - 1
        d &= d - 1
        m |= int(compat_row[t])
    return m


def _pick(rng: Rng, domain: int, weights: np.ndarray) -> int:
    bits = [t for t in range(64) if (domain >> t) & 1]
    total = int(sum(int(weights[t]) for t in bits))
    if not total:
        return bits[0]
    r = rng.next() % total
    for t in bits:
        w = int(weights[t])
        if r < w:
            return t
        r -= w
    return bits[0]


def density_words(density: np.ndarray) -> np.ndarray:
    """(512,) densities in [0,1] -> 8 words of 4-bit buckets."""
    buckets = np.clip(np.asarray(density, np.float64) * 16.0, 0, 15).astype(np.int64)
    words = np.zeros(NC // 16, dtype=np.uint64)
    for i in range(NC):
        words[i >> 4] |= np.uint64(int(buckets[i]) << ((i & 15) * 4))
    return words


def buckets_from_words(words: np.ndarray) -> np.ndarray:
    return np.array([(int(words[i >> 4]) >> ((i & 15) * 4)) & 0xF for i in range(NC)],
                    dtype=np.int64)


def socket_table(ts: Tileset, tol: int) -> np.ndarray:
    """table[d][s] = mask of tiles whose socket at d differs from s in <= tol bits."""
    table = np.zeros((6, 16), dtype=np.uint64)
    pops = np.array([[bin(v).count("1") for v in range(16)]])
    for d in range(6):
        dist = pops[0][np.bitwise_xor(ts.sockets[:, d].astype(int)[None, :],
                                      np.arange(16)[:, None])]
        for s in range(16):
            table[d, s] = sum(1 << int(t) for t in np.nonzero(dist[s] <= tol)[0])
    return table


def _seam_mask(ts, table, ndom: int, direction: int) -> int:
    m = 0
    d = ndom
    while d:
        t = (d & -d).bit_length() - 1
        d &= d - 1
        m |= int(table[direction][int(ts.sockets[t, direction ^ 1])])
    return m


def generate_chunk(ts: Tileset, cx: int, cy: int, cz: int, seed: int, *,
                   world: dict | None = None, density: np.ndarray | None = None,
                   tolerance: int = 0) -> tuple[np.ndarray, int]:
    """One attempt.  Returns ``(tiles, tolerance)``; all-255 when unsatisfiable.

    ``tolerance`` = -1 selects, per boundary cell, the smallest tolerance
    (0..MAX_TOL) at which that cell's neighbour constraints are satisfiable.
    """
    world = world or {}
    buckets = buckets_from_words(density_words(
        np.full(NC, 0.5) if density is None else density))
    tables = {t: socket_table(ts, t) for t in range(MAX_TOL + 1) if t >= tolerance or tolerance < 0}
    full = ts.full_mask()
    compat = ts.compat
    rng = Rng(seed)
    used = 0

    # 1) constraints of the chunks that already exist; open borders are free
    dom = [full] * NC
    for cell in range(NC):
        x, y, z = COORDS[cell]
        if 1 <= x <= CH - 2 and 1 <= y <= CH - 2 and 1 <= z <= CH - 2:
            continue
        hits = []
        for direction, (dx, dy, dz) in enumerate(DIRS):
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < CH and 0 <= ny < CH and 0 <= nz < CH:
                continue
            qx = cx + (1 if nx >= CH else -1 if nx < 0 else 0)
            qy = cy + (1 if ny >= CH else -1 if ny < 0 else 0)
            qz = cz + (1 if nz >= CH else -1 if nz < 0 else 0)
            ndom = world.get((qx, qy, qz, idx_of(nx % CH, ny % CH, nz % CH)))
            if ndom is not None:
                hits.append((direction, ndom))
        if not hits:
            continue
        if tolerance >= 0:
            d = full
            for direction, ndom in hits:
                d &= _seam_mask(ts, tables[tolerance], ndom, direction)
                if not d:
                    return FAILED.copy(), tolerance
            dom[cell] = d
            used = max(used, tolerance)
            continue
        d = 0
        for tol in range(MAX_TOL + 1):
            d = full
            for direction, ndom in hits:
                d &= _seam_mask(ts, tables[tol], ndom, direction)
                if not d:
                    break
            if d:
                used = max(used, tol)
                break
        if not d:
            return FAILED.copy(), MAX_TOL
        dom[cell] = d
    dirty = {i for i in range(NC) if dom[i] != full}
    if not _propagate(dom, dirty, compat):
        return FAILED.copy(), used

    # 2) collapse the minimum-entropy cell until the chunk is complete
    for _ in range(NC):
        # MRV with a random tie break: collapsing in raster order makes
        # neighbouring slices repeat the same pattern (classic WFC artefact).
        best, best_pc, best_draw = -1, 65, 0
        for i in range(NC):
            pc = dom[i].bit_count()
            if pc <= 1 or pc > best_pc:
                continue
            draw = rng.next()
            if pc < best_pc or draw < best_draw:
                best, best_pc, best_draw = i, pc, draw
        if best < 0:
            return np.array([dom[i].bit_length() - 1 for i in range(NC)], np.uint8), used
        t = _pick(rng, dom[best], ts.priors[buckets[best]])
        dom[best] = 1 << t
        if not _propagate(dom, {best}, compat):
            return FAILED.copy(), used
    return np.array([dom[i].bit_length() - 1 for i in range(NC)], np.uint8), used


# The kernel's retry ladder (see sw_kernel_main.cpp).
LADDER = (-1, 2, 4)


def run(ts: Tileset, cx: int, cy: int, cz: int, seed: int, *,
        world: dict | None = None, density: np.ndarray | None = None,
        max_attempts: int = 3) -> tuple[np.ndarray, int, int]:
    """The kernel's retry ladder.  Returns ``(tiles, tolerance, attempt)``."""
    attempt = 0
    last = 0
    for level in LADDER:
        for a in range(max_attempts):
            tiles, used = generate_chunk(
                ts, cx, cy, cz, seed + a * 0x9E3779B97F4A7C15,
                world=world, density=density, tolerance=level)
            attempt += 1
            last = used
            if not (tiles == UNSET).any():
                return tiles, used, attempt
    return FAILED.copy(), last, attempt


def _propagate(dom: list[int], dirty: set[int], compat: np.ndarray) -> bool:
    while dirty:
        current, dirty = dirty, set()
        for cell in current:
            d = dom[cell]
            if not d:
                return False
            for direction in range(6):
                n = NEIGHBOUR[cell][direction]
                if n < 0:
                    continue
                nd = dom[n] & allowed_mask(compat[direction], d)
                if nd != dom[n]:
                    if not nd:
                        return False
                    dom[n] = nd
                    dirty.add(n)
    return True


# ---------------------------------------------------------------------------
# Validation of accelerator output
# ---------------------------------------------------------------------------

def check_chunk(ts: Tileset, tiles: np.ndarray) -> list[tuple[int, int, int]]:
    """Strict face-adjacency violations inside one chunk."""
    bad = []
    for cell in range(NC):
        t = int(tiles[cell])
        if t == UNSET:
            continue
        for direction in range(6):
            n = NEIGHBOUR[cell][direction]
            if n < 0:
                continue
            u = int(tiles[n])
            if u == UNSET:
                continue
            if not (int(ts.compat[direction][t]) >> u) & 1:
                bad.append((cell, direction, n))
    return bad


def check_seam(ts: Tileset, a: np.ndarray, b: np.ndarray, axis: int) -> int:
    """Number of voxel mismatches on the shared face of ``a`` (low) and ``b``."""
    bad = 0
    for cell in range(NC):
        xyz = COORDS[cell]
        if xyz[axis] != CH - 1:
            continue
        direction = axis * 2
        # The neighbour lies on b's low face; NEIGHBOUR[cell][direction] is -1
        # for a boundary cell, so wrap the local coordinates explicitly.
        nb = list(xyz)
        nb[axis] = 0
        n = idx_of(*nb)
        t, u = int(a[cell]), int(b[n])
        bad += bin(int(ts.sockets[t, direction]) ^ int(ts.sockets[u, direction ^ 1])).count("1")
    return bad
