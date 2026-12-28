#!/usr/bin/env python3
"""Start the standalone WFC world server.

Examples:
    WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
        python3 world-server/server.py --allow-insecure
    WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
        python3 world-server/server.py --trusted-proxy
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from aiohttp import web  # noqa: E402

from world_server.app import create_app  # noqa: E402
from world_server.config import (  # noqa: E402
    WORLD_FORMATS, Config, all_csg_presets, all_world_modes,
    resolve_world_settings,
)
from world_server.store import read_world_meta  # noqa: E402


def _remove_db_files(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        try:
            Path(str(path) + suffix).unlink()
        except FileNotFoundError:
            pass


def _read_password(args) -> str:
    if args.password_file:
        try:
            value = Path(args.password_file).read_text().rstrip("\r\n")
        except OSError as exc:
            raise SystemExit(f"cannot read password file: {exc}")
        if not value:
            raise SystemExit("password file is empty")
        return value
    env = os.environ.get("WFC_SERVER_PASSWORD")
    if env:
        return env
    if args.password is not None:
        logging.getLogger("world_server").warning(
            "--password is visible in the process list; prefer WFC_SERVER_PASSWORD "
            "or --password-file"
        )
        if args.password:
            return args.password
    raise SystemExit(
        "no password configured: set WFC_SERVER_PASSWORD, pass --password-file, "
        "or (for testing) --password"
    )


def _read_admin_password(args) -> str:
    if args.admin_password_file:
        try:
            value = Path(args.admin_password_file).read_text().rstrip("\r\n")
        except OSError as exc:
            raise SystemExit(f"cannot read admin password file: {exc}")
        if not value:
            raise SystemExit("admin password file is empty")
        return value
    env = os.environ.get("WFC_ADMIN_PASSWORD")
    if env:
        return env
    if args.admin_password is not None:
        logging.getLogger("world_server").warning(
            "--admin-password is visible in the process list; prefer "
            "WFC_ADMIN_PASSWORD or --admin-password-file"
        )
        return args.admin_password
    return ""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="listen address (default 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--password-file", help="file containing the shared user password")
    ap.add_argument("--password", help="shared user password (prefer env/file)")
    ap.add_argument("--admin-password-file",
                    help="file containing the separate admin password (or WFC_ADMIN_PASSWORD)")
    ap.add_argument("--admin-password",
                    help="separate admin password (prefer env/file)")
    ap.add_argument("--allow-insecure", action="store_true",
                    help="allow auth over plain HTTP/WS (local testing / trusted LAN)")
    ap.add_argument("--trusted-proxy", action="store_true",
                    help="trust X-Forwarded-Proto/For from a reverse proxy; "
                         "TLS is required unless --allow-insecure is also set")
    ap.add_argument("--db", default=str(HERE / "data" / "world.sqlite3"),
                    help="SQLite canonical chunk store")
    ap.add_argument("--reset-db", action="store_true",
                    help="wipe the canonical store before starting and use the CLI "
                         "world settings (or defaults) instead of the stored ones")
    ap.add_argument("--ephemeral", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="keep chunks in RAM only: no SQLite DB or other world files "
                         "are read or written; settings come from CLI/defaults "
                         "(default: on; use --no-ephemeral to persist)")
    ap.add_argument("--format", default=None, choices=WORLD_FORMATS,
                    help="chunk-source format: chunks (per-chunk WFC/LNH layers), "
                         "morton (global Morton-key LNH world), or wfc-tileset "
                         "(floating WFC tileset gallery, CPU-only, no GPC) "
                         "(default: stored, else chunks)")
    ap.add_argument("--preset", default=None,
                    help="tileset preset: caves|islands|terrain|spires|arches|grove "
                         "(wfc-tileset shows this preset's tiles; default: "
                         "stored world, else grove)")
    ap.add_argument("--field", default=None,
                    help="density field: uniform|terrain|caverns|islands|spires|plateaus "
                         "(ignored by wfc-tileset; default: stored world, else caverns)")
    ap.add_argument("--canopy", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="enable the sweeping canopy overlay for all chunks modes "
                         "(ignored by wfc-tileset/morton; default: stored world, else off)")
    ap.add_argument("--biomes", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="enable regional biome variation for chunks wfc/hybrid and "
                         "morton hierarchical (ignored by other modes; default: "
                         "stored world, else off)")
    ap.add_argument("--mode", default=None, choices=all_world_modes(),
                    help="generation mode: chunks uses wfc (standard WFC, "
                         "optional --canopy overlay), hybrid (WFC + canopy "
                         "composed via LNH CSG), primitives (LNH-only CSG "
                         "presets, optional --canopy overlay), pruned (seeded "
                         "candidate scaffolds + erosion + LNH BFS pruning, "
                         "optional --canopy overlay); morton uses "
                         "fields, csg, graph (persistent feature-graph), "
                         "percolation (connected-component caves), regions "
                         "(region-graph macro terrain) or hierarchical "
                         "(4³ macro + 2³ fine WFC in Morton-keyed LNH); "
                         "wfc-tileset uses fine (2³ tile board) or macro "
                         "(4³ macro tile board) (default: stored, else "
                         "wfc/fields/fine)")
    ap.add_argument("--seed", type=int, default=None,
                    help="world seed (ignored by wfc-tileset; default: stored world, else 20260214)")
    ap.add_argument("--solidity", type=float, default=None,
                    help="density field solidity (ignored by wfc-tileset; default: stored world, else 0.30)")
    ap.add_argument("--attempts", type=int, default=None,
                    help="attempts per seam-tolerance step (ignored by wfc-tileset; default: stored world, else 4)")
    ap.add_argument("--csg-preset", default=None, choices=all_csg_presets(),
                    help="CSG geometry preset: chunks primitives uses "
                         "garden|spires|caverns|crystals, pruned uses "
                         "lattice|roots|coral|ruins; morton fields uses "
                         "hills|caverns, morton csg uses garden|spires, "
                         "morton graph uses chambers|bridges, morton "
                         "percolation uses caverns|channels, morton regions "
                         "uses hills|caverns; morton hierarchical and "
                         "wfc-tileset ignore it (default: stored world, else "
                         "spires for primitives, otherwise the mode's first "
                         "preset)")
    ap.add_argument("--view-radius", type=float, default=None,
                    help="horizontal (XZ) chunk radius around each camera (0..12); "
                         "fractional values allowed (default: stored, else 5)")
    ap.add_argument("--view-height", type=float, default=None,
                    help="vertical (Y) chunk half-height around each camera (0..12); "
                         "fractional values allowed (default: stored, else 5)")
    ap.add_argument("--memory-chunks", type=int, default=None,
                    help="hot chunk payloads kept in server RAM (default: stored, else 2000)")
    ap.add_argument("--lnh-chunks", type=int, default=None,
                    help="chunks kept in GPC LNH as seam constraints (default: stored, else 2000)")
    ap.add_argument("--kernel-dir", default=str(ROOT / "kernel"))
    ap.add_argument("--device", default=os.environ.get("GPC_DEVICE"))
    ap.add_argument("--no-build", action="store_true",
                    help="do not rebuild the GPC kernel image before loading it")
    ap.add_argument("--stats-interval", type=float, default=1.0)
    ap.add_argument("--log-level", default="INFO")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("world_server")
    admin_password = _read_admin_password(args)
    if not admin_password:
        log.warning("WFC_ADMIN_PASSWORD is not set: admin actions (reset/settings/"
                    "shutdown) are disabled")
    db_path = Path(args.db)
    if args.ephemeral and args.reset_db:
        log.error("--ephemeral and --reset-db cannot be combined; "
                  "pass --no-ephemeral to use --reset-db")
        return 1
    if args.ephemeral:
        db_meta = None
        log.warning("--ephemeral: chunks live in RAM only; no database is read or written")
    else:
        if args.reset_db:
            _remove_db_files(db_path)
            log.warning("--reset-db: wiped %s; starting a fresh world from CLI settings",
                        db_path)
        db_meta = None if args.reset_db else read_world_meta(db_path)
    try:
        world = resolve_world_settings({
            "format": args.format,
            "preset": args.preset, "field": args.field,
            "canopy": args.canopy, "biomes": args.biomes, "mode": args.mode,
            "seed": args.seed, "solidity": args.solidity,
            "attempts": args.attempts, "csg_preset": args.csg_preset,
            "view_radius": args.view_radius, "view_height": args.view_height,
            "memory_chunks": args.memory_chunks, "lnh_chunks": args.lnh_chunks,
        }, db_meta)
    except ValueError as exc:
        log.error("startup failed: %s", exc)
        return 1
    if db_meta is not None:
        log.info("resuming stored world settings: format=%s %s/%s canopy=%s "
                 "biomes=%s mode=%s seed=%s solidity=%s attempts=%s radius=%s "
                 "height=%s memory=%s lnh=%s",
                 world["format"], world["preset"],
                 world["field"], world["canopy"], world["biomes"],
                 world["mode"], world["seed"],
                 world["solidity"], world["attempts"], world["view_radius"],
                 world["view_height"], world["memory_chunks"], world["lnh_chunks"])
    config = Config(
        host=args.host, port=args.port, password=_read_password(args),
        admin_password=admin_password,
        allow_insecure=args.allow_insecure, trusted_proxy=args.trusted_proxy,
        format=world["format"],
        preset=world["preset"], field=world["field"],
        canopy=world["canopy"], biomes=world["biomes"], mode=world["mode"],
        seed=world["seed"], solidity=world["solidity"], attempts=world["attempts"],
        csg_preset=world["csg_preset"],
        view_radius=world["view_radius"], view_height=world["view_height"],
        memory_chunks=world["memory_chunks"],
        lnh_chunks=world["lnh_chunks"], ephemeral=args.ephemeral,
        db_path=db_path,
        kernel_dir=Path(args.kernel_dir), device=args.device,
        build_kernel=not args.no_build, stats_interval=args.stats_interval,
    )
    log.info("loading world format=%s %s/%s canopy=%s biomes=%s mode=%s "
             "seed=%s, db=%s",
             config.format, config.preset, config.field, config.canopy,
             config.biomes, config.mode, config.seed,
             "memory" if config.ephemeral else config.db_path)
    try:
        app = create_app(config)
    except Exception as exc:
        log.error("startup failed: %s", exc)
        return 1
    if config.allow_insecure:
        log.warning("--allow-insecure: the password and chunks travel unencrypted; "
                    "use only on localhost or a trusted LAN")
    elif not config.trusted_proxy:
        log.info("TLS is required for WebSocket auth; pass --trusted-proxy behind a "
                 "TLS reverse proxy or --allow-insecure for local testing")
    web.run_app(app, host=config.host, port=config.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
