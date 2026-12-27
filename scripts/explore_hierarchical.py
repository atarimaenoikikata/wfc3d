#!/usr/bin/env python3
"""Visual comparison harness: standard WFC vs hierarchical (macro+fine) WFC.

Runs CPU-only reference WFC and the hierarchical prototype on matching regions
(same preset, field, seed, chunk coordinates), saves side-by-side PNG previews
under ``results/`` and prints seam/timing/grid-artefact statistics.

Matplotlib is not required: images are produced with ``wfc3d.plot.iso_render``
(pure NumPy ray caster) plus ``plot.region_volume`` / ``plot.colour_lut`` and a
tiny stdlib PNG writer.  A 3x5 bitmap font labels the panels.

Examples
--------
    python3 scripts/explore_hierarchical.py
    python3 scripts/explore_hierarchical.py --presets caves --tag limit24 \
        --macro-limit 24
    python3 scripts/explore_hierarchical.py --presets grove --tag mid \
        --macro-adjust mid --macro-sharpness 2
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wfc3d import density as dn
from wfc3d import hierarchical as hw
from wfc3d import plot
from wfc3d import reference as rf
from wfc3d.samples import PRESET_OPTIONS, make_sample
from wfc3d.tileset import DIRS, get as get_fine_tileset
from wfc3d.world import CHUNK_VOX, chunk_seed

# ---------------------------------------------------------------------------
# Default regions / fields per preset
# ---------------------------------------------------------------------------

DEFAULT_CASES = {
    # preset: (field, coords, field_args)
    "caves": ("caverns",
              [(x, y, z) for x in (0, 1) for y in (-1, 0) for z in (0, 1)],
              {"solidity": 0.35}),
    "grove": ("plateaus",
              [(x, y, z) for x in (0, 1) for y in (-1, 0) for z in (0, 1)],
              {"solidity": 0.85}),
    "terrain": ("terrain",
                [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)],
                {"solidity": 0.55}),
    "spires": ("spires",
               [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)],
               {"solidity": 0.45}),
    "arches": ("uniform",
               [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)],
               {"solidity": 0.35}),
}


# ---------------------------------------------------------------------------
# Voxel helpers / world adapters
# ---------------------------------------------------------------------------

def fine_tiles_to_voxels(ts, tiles: np.ndarray) -> np.ndarray:
    """(512,) tile ids -> (16,16,16) material array (World._raw_voxels layout)."""
    mats = ts.tile_materials()[np.asarray(tiles, dtype=np.int64)]
    return (mats.reshape(8, 8, 8, 2, 2, 2)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(CHUNK_VOX, CHUNK_VOX, CHUNK_VOX))


class VolumeWorld:
    """Minimal ``World``-like adapter for ``wfc3d.plot`` helpers."""

    def __init__(self, tileset, chunks: dict):
        self.tileset = tileset
        self._chunks = {tuple(int(v) for v in c): v for c, v in chunks.items()}

    def voxels(self, coords) -> np.ndarray:
        return self._chunks[tuple(int(v) for v in coords)]


# ---------------------------------------------------------------------------
# Standard reference WFC region (World-like neighbour-first order)
# ---------------------------------------------------------------------------

def generate_standard_region(ts, coords, seed: int, field: str,
                             field_args: dict, *, max_attempts: int = 4):
    coords = [tuple(int(v) for v in c) for c in coords]
    pending = set(coords)
    present: set[tuple[int, int, int]] = set()
    world: dict = {}
    tiles_by_chunk: dict = {}
    vox_by_chunk: dict = {}
    stats = {"time": 0.0, "attempts": 0, "relaxed": 0, "max_tol": 0}
    t0 = time.perf_counter()
    while pending:
        def key(c):
            cx, cy, cz = c
            n = sum(1 for dx, dy, dz in DIRS
                    if (cx + dx, cy + dy, cz + dz) in present)
            return (-n, c)
        best = min(pending, key=key)
        vol = dn.field(field, *best, 1, 1, 1, **field_args)
        dens = dn.chunk_density(vol, *best, origin=best)
        s = chunk_seed(seed, *best)
        tiles, tol, att = rf.run(ts, *best, s, world=world, density=dens,
                                 max_attempts=max_attempts)
        if (tiles == rf.UNSET).any():
            raise RuntimeError(f"standard WFC failed for chunk {best}")
        for cell, t in enumerate(tiles):
            world[best + (cell,)] = 1 << int(t)
        tiles_by_chunk[best] = tiles
        vox_by_chunk[best] = fine_tiles_to_voxels(ts, tiles)
        stats["attempts"] += int(att)
        stats["max_tol"] = max(stats["max_tol"], int(tol))
        if tol:
            stats["relaxed"] += 1
        present.add(best)
        pending.discard(best)
    stats["time"] = time.perf_counter() - t0
    return VolumeWorld(ts, vox_by_chunk), tiles_by_chunk, stats


def true_fine_seam_bits(ts, a: np.ndarray, b: np.ndarray, axis: int) -> int:
    """Shared-face voxel mismatches between low chunk ``a`` and ``b``.

    Uses wrapped local coordinates (the fixed ``reference.check_seam`` logic)
    so the comparison is with the matching cell on b's low face.
    """
    bad = 0
    for cell in range(rf.NC):
        xyz = rf.COORDS[cell]
        if xyz[axis] != rf.CH - 1:
            continue
        nb = list(xyz)
        nb[axis] = 0
        n = rf.idx_of(*nb)
        t, u = int(a[cell]), int(b[n])
        bad += bin(int(ts.sockets[t, axis * 2])
                   ^ int(ts.sockets[u, axis * 2 + 1])).count("1")
    return bad


def true_macro_seam_bits(mts, a: np.ndarray, b: np.ndarray,
                         axis: int) -> int:
    """Shared-face macro socket bit mismatches (see above)."""
    bad = 0
    for cell, xyz in enumerate(hw.MACRO_COORDS):
        if xyz[axis] != hw.MACRO_CH - 1:
            continue
        nb = list(xyz)
        nb[axis] = 0
        n = hw.macro_idx_of(*nb)
        t, u = int(a[cell]), int(b[n])
        bad += int(int(mts.macro_face[axis * 2, t])
                   ^ int(mts.macro_face[axis * 2 + 1, u])).bit_count()
    return bad


def standard_seam_stats(ts, tiles_by_chunk, coords):
    total_bits = 0
    planes = 0
    for c in coords:
        c = tuple(int(v) for v in c)
        for axis in range(3):
            other = list(c)
            other[axis] += 1
            other = tuple(other)
            if other in tiles_by_chunk:
                total_bits += true_fine_seam_bits(
                    ts, tiles_by_chunk[c], tiles_by_chunk[other], axis)
                planes += 1
    adj_bad = sum(len(rf.check_chunk(ts, t))
                  for t in tiles_by_chunk.values())
    return {"seam_bits": int(total_bits), "planes": planes,
            "adj_violations": int(adj_bad)}


# ---------------------------------------------------------------------------
# Hierarchical macro tileset variants
# ---------------------------------------------------------------------------

def _adjust_mid(tile, count):
    """Down-weight near-trivial 4x4x4 patterns, boost intermediate fills."""
    if tile.name in ("air", "solid"):
        return float(count)
    p = tile.fill / 64.0
    return float(count) * (0.08 + 8.0 * p * (1.0 - p))


def _adjust_flatten(tile, count):
    """Use uniform weights for all non-trivial patterns."""
    if tile.name in ("air", "solid"):
        return float(count)
    return 1.0


ADJUSTERS = {"none": None, "mid": _adjust_mid, "flat": _adjust_flatten}


def _synthetic_macro_patterns(ts, n_samples: int = 500, seed: int = 12345):
    """4x4x4 patterns built from 2x2x2 fine-tile WFC blocks (always fine-fillable).

    Each pattern is the occupancy of a solved 2x2x2 block of fine tiles, so its
    outer 16-bit sockets are guaranteed to admit a fine filling.  This is an
    exploratory alternative to scanning raw stride-1 4x4x4 sample windows.
    """
    rng = rf.Rng(int(seed))
    full = ts.full_mask()
    counts: dict[int, int] = {}
    for _ in range(int(n_samples)):
        bucket = int(rng.next() % 16)
        for _try in range(24):
            dom = [full] * 8
            ok = True
            for _step in range(8):
                choices = [i for i in range(8) if dom[i].bit_count() > 1]
                if not choices:
                    break
                cell = choices[rng.next() % len(choices)]
                t = rf._pick(rng, dom[cell], ts.priors[bucket])
                dom[cell] = 1 << t
                if not hw._sub_propagate(dom, {cell}, ts.compat):
                    ok = False
                    break
            if not ok:
                continue
            bits = 0
            for cell, (sx, sy, sz) in enumerate(hw.SUB_COORDS):
                tbits = ts.tiles[dom[cell].bit_length() - 1].bits
                for v in range(8):
                    if (tbits >> v) & 1:
                        lx, ly, lz = (v >> 2) & 1, (v >> 1) & 1, v & 1
                        x, y, z = 2 * sx + lx, 2 * sy + ly, 2 * sz + lz
                        bits |= 1 << (x * 16 + y * 4 + z)
            counts[bits] = counts.get(bits, 0) + 1
            break
    return counts


def _mts_from_pattern_counts(counts: dict[int, int], *, limit: int = 62,
                             trivial_weight: float = 0.02,
                             prior_sharpness: float = 4.0,
                             adjust: str = "none"):
    trivial = (0, hw.MACRO_BITS_SOLID)
    eligible = sorted(((b, c) for b, c in counts.items() if b not in trivial),
                      key=lambda kv: (-kv[1], kv[0]))[:limit]
    tiles, weights = [], []
    for i, (bits, c) in enumerate(eligible):
        tile = hw.MacroTile(f"p{i}", bits)
        w = float(c)
        if ADJUSTERS[adjust] is not None:
            w = float(ADJUSTERS[adjust](tile, c))
        tiles.append(tile)
        weights.append(w)
    mean = sum(weights) / max(len(weights), 1)
    for name, bits in (("air", 0), ("solid", hw.MACRO_BITS_SOLID)):
        if bits not in counts:
            continue
        tile = hw.MacroTile(name, bits)
        w = max(1.0, mean * trivial_weight)
        if ADJUSTERS[adjust] is not None:
            w = float(ADJUSTERS[adjust](tile, w))
        tiles.append(tile)
        weights.append(w)
    return hw.MacroTileset(tiles, np.array(weights, np.float64),
                           prior_sharpness=prior_sharpness)


def build_hier_tilesets(preset: str, *, macro_preset: str | None = None,
                        limit: int = 62,
                        trivial_weight: float | None = None,
                        prior_sharpness: float | None = None,
                        adjust: str = "none",
                        macro_source: str = "fine",
                        macro_profile: str | None = None,
                        sample_kw: dict | None = None):
    sample_kw = dict(sample_kw or {})
    if macro_source == "fine":
        if adjust != "none":
            fine_ts = get_fine_tileset(preset, **sample_kw)
            mts = hw.from_fine_tileset(
                fine_ts, limit=limit,
                trivial_weight=(1.0 if trivial_weight is None
                                else float(trivial_weight)),
                prior_sharpness=(4.0 if prior_sharpness is None
                                 else float(prior_sharpness)),
                profile=macro_profile, weight_adjust=ADJUSTERS[adjust])
            return fine_ts, mts
        return hw.learn_for_preset(
            preset, limit=limit, trivial_weight=trivial_weight,
            prior_sharpness=prior_sharpness, profile=macro_profile,
            **sample_kw)
    fine_ts = get_fine_tileset(preset, **sample_kw)
    tw = 0.02 if trivial_weight is None else float(trivial_weight)
    sharp = 4.0 if prior_sharpness is None else float(prior_sharpness)
    if macro_source == "synthetic":
        counts = _synthetic_macro_patterns(fine_ts, n_samples=800)
        mts = _mts_from_pattern_counts(
            counts, limit=limit, trivial_weight=tw,
            prior_sharpness=sharp, adjust=adjust)
        return fine_ts, mts
    src = macro_preset or preset
    options = dict(PRESET_OPTIONS.get(src, {}))
    builder_kw = {k: options[k] for k in options if k in hw._SAMPLE_KEYS}
    builder_kw.update(sample_kw)
    sample = make_sample(src, **builder_kw)
    mts = hw.from_sample(sample, limit=limit, trivial_weight=tw,
                         prior_sharpness=sharp,
                         weight_adjust=ADJUSTERS[adjust])
    return fine_ts, mts


def generate_hier_region(fine_ts, mts, coords, seed: int, field: str,
                         field_args: dict, *, max_attempts: int = 4):
    coords = [tuple(int(v) for v in c) for c in coords]
    fw: dict = {}
    mw: dict = {}
    t0 = time.perf_counter()
    results, vol, origin = hw.generate_region(
        fine_ts, mts, coords, seed, field=field, field_args=field_args,
        max_attempts=max_attempts, fine_world=fw, macro_world=mw,
        return_volume=True)
    dt = time.perf_counter() - t0
    chunks = {}
    for c, r in results.items():
        chunks[c] = r.voxels
    stats = {
        "time": dt,
        "fine_attempts": int(sum(r.fine_attempts for r in results.values())),
        "macro_attempts": int(sum(r.macro_attempts for r in results.values())),
        "max_macro_tol": int(max(r.macro_tolerance for r in results.values())),
        "max_fine_tol": int(max(r.fine_tolerance for r in results.values())),
        "relaxed": int(sum(1 for r in results.values()
                           if r.macro_tolerance or r.fine_tolerance)),
    }
    return VolumeWorld(fine_ts, chunks), results, fw, mw, stats


# ---------------------------------------------------------------------------
# Quantitative metrics
# ---------------------------------------------------------------------------

def material_histogram(vol: np.ndarray) -> dict[int, int]:
    vals, counts = np.unique(vol, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts) if int(v) != 0}


def grid_alignment(vol: np.ndarray, period: int = 4) -> dict:
    """Fraction of solid/air transitions lying on planes divisible by period.

    A random field gives ~1/period (0.25 for the 4-voxel macro grid).  Strongly
    elevated values flag macro-grid (blockiness / flat-wall) artefacts.
    """
    occ = vol != 0
    total = aligned = 0
    for axis in range(3):
        a = np.take(occ, np.arange(1, occ.shape[axis]), axis=axis)
        b = np.take(occ, np.arange(0, occ.shape[axis] - 1), axis=axis)
        trans = a != b
        idx = np.arange(1, occ.shape[axis])
        shape = [1, 1, 1]
        shape[axis] = len(idx)
        mask = (idx % period == 0).reshape(shape)
        total += int(trans.sum())
        aligned += int((trans & mask).sum())
    frac = aligned / total if total else 0.0
    return {"transitions": total, "on_grid": aligned,
            "frac": round(frac, 4), "baseline": round(1.0 / period, 4)}


def macro_cell_stats(vol: np.ndarray) -> dict:
    """Fraction of 4x4x4 blocks that are all-air / all-solid / mixed."""
    occ = (vol != 0).astype(np.uint8)
    nx, ny, nz = occ.shape
    a = occ.reshape(nx // 4, 4, ny // 4, 4, nz // 4, 4)
    a = a.transpose(0, 2, 4, 1, 3, 5).reshape(-1, 64)
    s = a.sum(axis=1)
    return {"air": round(float((s == 0).mean()), 3),
            "solid": round(float((s == 64).mean()), 3),
            "mixed": round(float(((s > 0) & (s < 64)).mean()), 3)}


def volume_metrics(vol: np.ndarray) -> dict:
    return {
        "fill": round(float((vol != 0).mean()), 4),
        "materials": material_histogram(vol),
        "grid4": grid_alignment(vol, 4),
        "grid2": grid_alignment(vol, 2),
        "macro_blocks": macro_cell_stats(vol),
    }


# ---------------------------------------------------------------------------
# Tiny PNG writer + bitmap font (no matplotlib / PIL dependency)
# ---------------------------------------------------------------------------

_FONT = {
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"),
    "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"),
    "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"),
    "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "101", "110", "101", "101"),
    "L": ("100", "100", "100", "100", "111"),
    "M": ("101", "111", "111", "101", "101"),
    "N": ("101", "111", "111", "111", "101"),
    "O": ("010", "101", "101", "101", "010"),
    "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "111", "011"),
    "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"),
    "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"),
    "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"),
    "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"),
    "Z": ("111", "001", "010", "100", "111"),
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("110", "001", "010", "100", "111"),
    "3": ("110", "001", "010", "001", "110"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "110", "001", "110"),
    "6": ("011", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "110"),
    " ": ("000", "000", "000", "000", "000"),
    "-": ("000", "000", "111", "000", "000"),
    ".": ("000", "000", "000", "000", "010"),
    "_": ("000", "000", "000", "000", "111"),
    "/": ("001", "001", "010", "100", "100"),
    ":": ("000", "010", "000", "010", "000"),
}


def draw_text(canvas: np.ndarray, x: int, y: int, text: str,
              color=(219, 230, 245), scale: int = 2) -> None:
    h, w, _ = canvas.shape
    cx = x
    for ch in text.upper():
        glyph = _FONT.get(ch, _FONT[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    y0 = y + gy * scale
                    x0 = cx + gx * scale
                    if 0 <= y0 < h - scale and 0 <= x0 < w - scale:
                        canvas[y0:y0 + scale, x0:x0 + scale] = color
        cx += 4 * scale


def write_png(path: Path, rgb: np.ndarray) -> None:
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


# ---------------------------------------------------------------------------
# Panels / composites
# ---------------------------------------------------------------------------

BG = np.array([10, 13, 18], dtype=np.uint8)


def upscale(img: np.ndarray, scale: int) -> np.ndarray:
    return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)


def slice_panel(world, coords, *, index: int | None = None,
                scale: int = 4) -> np.ndarray:
    """Three orthogonal slices like ``plot.orthoview`` (pure NumPy layout)."""
    vol, _origin = plot.region_volume(world, coords)
    lut = plot.colour_lut(world.tileset.palette)
    img = lut[vol]
    if index is None:
        index = vol.shape[0] // 2
    panels = []
    for a in (2, 0, 1):
        sl = np.take(img, index, axis=a)
        if a == 2:
            sl = sl.transpose(1, 0, 2)
        sl = sl[::-1]                    # imshow(origin="lower")
        panels.append(upscale(sl, scale))
    return np.concatenate(panels, axis=1)


def make_compare_png(path: Path, preset: str, field: str,
                     std_world, hier_world, coords, *, size: int = 380):
    title_h = 30
    pad = 8
    iso_std = plot.iso_render(std_world, coords, size=size,
                              yaw=-0.72, pitch=0.55)
    iso_hier = plot.iso_render(hier_world, coords, size=size,
                               yaw=-0.72, pitch=0.55)
    cut_std = plot.iso_render(std_world, coords, size=size,
                              yaw=-0.72, pitch=0.75, clip=0.5, clip_axis=1)
    cut_hier = plot.iso_render(hier_world, coords, size=size,
                               yaw=-0.72, pitch=0.75, clip=0.5, clip_axis=1)
    top = np.concatenate([iso_std, iso_hier], axis=1)
    bot = np.concatenate([cut_std, cut_hier], axis=1)
    W = top.shape[1] + 2 * pad
    H = title_h + top.shape[0] + pad + bot.shape[0] + pad
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:] = BG
    canvas[title_h:title_h + top.shape[0], pad:pad + top.shape[1]] = \
        (np.clip(top, 0, 1) * 255).astype(np.uint8)
    y2 = title_h + top.shape[0] + pad
    canvas[y2:y2 + bot.shape[0], pad:pad + bot.shape[1]] = \
        (np.clip(bot, 0, 1) * 255).astype(np.uint8)
    draw_text(canvas, pad, 7, f"STANDARD {preset}/{field}")
    draw_text(canvas, pad + size, 7, "HIERARCHICAL", color=(255, 196, 120))
    draw_text(canvas, pad + 4, title_h + 4, "ISO")
    draw_text(canvas, pad + size + 4, title_h + 4, "ISO")
    draw_text(canvas, pad + 4, y2 + 4, "CUT Y 50%")
    draw_text(canvas, pad + size + 4, y2 + 4, "CUT Y 50%")
    write_png(path, canvas)


def make_slices_png(path: Path, preset: str, field: str,
                    std_world, hier_world, coords, *,
                    index: int | None = None, scale: int = 4):
    sp = slice_panel(std_world, coords, index=index, scale=scale)
    hp = slice_panel(hier_world, coords, index=index, scale=scale)
    title_h = 24
    pad = 6
    panel_w = sp.shape[1]
    W = panel_w + 2 * pad
    H = title_h + (sp.shape[0] + 24 + pad) * 2 + pad
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:] = BG
    y = 4
    draw_text(canvas, pad, y, f"STANDARD {preset}/{field} SLICES")
    y = title_h
    canvas[y:y + sp.shape[0], pad:pad + panel_w] = sp
    y += sp.shape[0] + 24
    draw_text(canvas, pad, y - 18, "HIERARCHICAL SLICES",
              color=(255, 196, 120))
    canvas[y:y + hp.shape[0], pad:pad + panel_w] = hp
    write_png(path, canvas)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_case(preset: str, *, seed: int, field: str | None = None,
             coords=None, field_args: dict | None = None,
             out_dir: Path = ROOT / "results", tag: str = "",
             macro_preset: str | None = None, macro_limit: int = 62,
             macro_sharpness: float | None = None,
             macro_trivial: float | None = None,
             macro_adjust: str = "none", macro_source: str = "fine",
             macro_profile: str | None = None,
             size: int = 380, images: bool = True,
             slices: bool = True, max_attempts: int = 4):
    def_field, def_coords, def_args = DEFAULT_CASES[preset]
    field = field or def_field
    coords = list(coords) if coords is not None else def_coords
    field_args = dict(def_args if field_args is None else field_args)
    suffix = f"_{tag}" if tag else ""

    t0 = time.perf_counter()
    fine_ts, mts = build_hier_tilesets(
        preset, macro_preset=macro_preset, limit=macro_limit,
        trivial_weight=macro_trivial, prior_sharpness=macro_sharpness,
        adjust=macro_adjust, macro_source=macro_source,
        macro_profile=macro_profile)
    allowed = hw.fine_compatible_macro_mask(fine_ts, mts)
    build_dt = time.perf_counter() - t0

    std_world, std_tiles, std_stats = generate_standard_region(
        fine_ts, coords, seed, field, field_args, max_attempts=max_attempts)
    hier_world, results, fw, mw, hier_stats = generate_hier_region(
        fine_ts, mts, coords, seed, field, field_args,
        max_attempts=max_attempts)

    std_vol, _ = plot.region_volume(std_world, coords)
    hier_vol, _ = plot.region_volume(hier_world, coords)
    std_metrics = volume_metrics(std_vol)
    hier_metrics = volume_metrics(hier_vol)
    std_seams = standard_seam_stats(fine_ts, std_tiles, coords)
    sr = hw.seam_report(fine_ts, mts, results)
    fine_seam = sum(v["fine"] for axes in sr.values()
                    for v in axes.values())
    macro_seam = sum(v["macro"] for axes in sr.values()
                     for v in axes.values())
    seam_planes = sum(len(axes) for axes in sr.values())
    # corrected (non-buggy) hierarchical cross-chunk seams
    true_fine_seam = 0
    true_macro_seam = 0
    norm_results = {tuple(int(v) for v in c): r for c, r in results.items()}
    for c in norm_results:
        for axis in range(3):
            other = list(c)
            other[axis] += 1
            other = tuple(other)
            if other in norm_results:
                true_fine_seam += true_fine_seam_bits(
                    fine_ts, norm_results[c].fine_tiles,
                    norm_results[other].fine_tiles, axis)
                true_macro_seam += true_macro_seam_bits(
                    mts, norm_results[c].macro_tiles,
                    norm_results[other].macro_tiles, axis)
    vw = hw.validate_world(fine_ts, mts, fw, mw)
    used_macro = [int(t) for r in results.values() for t in r.macro_tiles]
    macro_fills = [mts.tiles[t].fill for t in used_macro]
    macro_fill_hist = np.bincount(macro_fills, minlength=65)
    used_macro_unique = len(set(used_macro))

    tagtxt = f" L{macro_limit}"
    if macro_sharpness is not None:
        tagtxt += f" S{macro_sharpness:g}"
    if macro_profile:
        tagtxt += f" P:{macro_profile}"
    if macro_adjust != "none":
        tagtxt += f" {macro_adjust}"
    if macro_source == "synthetic":
        tagtxt += " SYNTH"
    elif macro_preset:
        tagtxt += f" M:{macro_preset}"
    elif macro_source == "sample":
        tagtxt += " SAMPLE"
    name = f"hier_{preset}{suffix}"
    if images:
        make_compare_png(out_dir / f"{name}_compare.png", preset, field,
                         std_world, hier_world, coords, size=size)
        if slices:
            make_slices_png(out_dir / f"{name}_slices.png", preset, field,
                            std_world, hier_world, coords)

    print(f"\n=== {preset} / {field} / seed {seed} / {len(coords)} chunks "
          f"({len(coords) * 16}^3-ish) {tagtxt} ===")
    print(f"  tilesets: fine={fine_ts.n} macro={mts.n} "
          f"fine-compatible={allowed.bit_count()}/{mts.n} "
          f"(build {build_dt:.2f}s)")
    print(f"  STANDARD: {std_stats['time']:.2f}s fill={std_metrics['fill']:.3f} "
          f"materials={std_metrics['materials']}")
    print(f"    attempts={std_stats['attempts']} relaxed={std_stats['relaxed']} "
          f"max_tol={std_stats['max_tol']} "
          f"seams={std_seams['seam_bits']} bits/{std_seams['planes']} planes "
          f"adj_viol={std_seams['adj_violations']}")
    print(f"    grid4={std_metrics['grid4']['frac']:.3f} "
          f"(base {std_metrics['grid4']['baseline']}) "
          f"grid2={std_metrics['grid2']['frac']:.3f} "
          f"macro_blocks={std_metrics['macro_blocks']}")
    print(f"  HIERARCHICAL: {hier_stats['time']:.2f}s "
          f"fill={hier_metrics['fill']:.3f} "
          f"materials={hier_metrics['materials']}")
    print(f"    fine_att={hier_stats['fine_attempts']} "
          f"macro_att={hier_stats['macro_attempts']} "
          f"relaxed_chunks={hier_stats['relaxed']}/{len(coords)} "
          f"max_tol(fine/macro)={hier_stats['max_fine_tol']}/"
          f"{hier_stats['max_macro_tol']}")
    print(f"    seams: fine={true_fine_seam} voxels macro={true_macro_seam} "
          f"socket-bits over {seam_planes} planes "
          f"(hw.seam_report fine={fine_seam} macro={macro_seam}); "
          f"validate_world fine_viol={vw['fine_violations']} "
          f"macro_viol={vw['macro_violations']}")
    print(f"    macro tiles used: {used_macro_unique}/{mts.n}, "
          f"fills min/mean/max={min(macro_fills)}/"
          f"{np.mean(macro_fills):.1f}/{max(macro_fills)}; "
          f"trivial(0/64) share="
          f"{sum(1 for f in macro_fills if f in (0, 64)) / len(macro_fills):.2f}")
    print(f"    grid4={hier_metrics['grid4']['frac']:.3f} "
          f"(base {hier_metrics['grid4']['baseline']}) "
          f"grid2={hier_metrics['grid2']['frac']:.3f} "
          f"macro_blocks={hier_metrics['macro_blocks']}")
    if images:
        print(f"  saved: {out_dir / (name + '_compare.png')}"
              + (f", {out_dir / (name + '_slices.png')}" if slices else ""))
    return {"preset": preset, "standard": std_metrics, "hier": hier_metrics}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--presets", default="caves,grove,terrain",
                    help="comma-separated presets (default caves,grove,terrain)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--field", default=None,
                    help="override density field (default per preset)")
    ap.add_argument("--solidity", type=float, default=None)
    ap.add_argument("--tag", default="",
                    help="suffix for output files, e.g. limit24")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--size", type=int, default=380)
    ap.add_argument("--no-slices", action="store_true")
    ap.add_argument("--no-images", action="store_true",
                    help="skip PNG rendering (stats only)")
    ap.add_argument("--macro-preset", default=None,
                    help="sample preset used to learn macro tiles")
    ap.add_argument("--macro-source", choices=("fine", "sample", "synthetic"),
                    default="fine",
                    help="macro tileset source: fine-fillable periodic "
                         "construction (default), legacy sample windows, or "
                         "independent synthetic fine-block sampling")
    ap.add_argument("--macro-profile", default=None,
                    help="periodic macro sampling profile override")
    ap.add_argument("--macro-limit", type=int, default=62)
    ap.add_argument("--macro-sharpness", type=float, default=None,
                    help="macro prior sharpness override (default: preset tuned)")
    ap.add_argument("--macro-trivial", type=float, default=None,
                    help="air/solid relative base weight override")
    ap.add_argument("--macro-adjust", choices=sorted(ADJUSTERS),
                    default="none")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    for preset in [p.strip() for p in args.presets.split(",") if p.strip()]:
        field_args = (None if args.solidity is None
                      else {"solidity": args.solidity})
        run_case(preset, seed=args.seed, field=args.field,
                 field_args=field_args, out_dir=out_dir, tag=args.tag,
                 macro_preset=args.macro_preset,
                 macro_limit=args.macro_limit,
                 macro_sharpness=args.macro_sharpness,
                 macro_trivial=args.macro_trivial,
                 macro_adjust=args.macro_adjust,
                 macro_source=args.macro_source,
                 macro_profile=args.macro_profile, size=args.size,
                 images=not args.no_images,
                 slices=not args.no_slices)
    return 0


if __name__ == "__main__":
    sys.exit(main())
