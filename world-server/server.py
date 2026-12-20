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
from world_server.config import Config  # noqa: E402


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
    ap.add_argument("--preset", default="caves",
                    help="tileset preset: caves|islands|terrain|spires|arches")
    ap.add_argument("--field", default="caverns",
                    help="density field: uniform|terrain|caverns|islands|spires")
    ap.add_argument("--seed", type=int, default=20260214)
    ap.add_argument("--solidity", type=float, default=0.30)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--view-radius", type=int, default=1,
                    help="chunk radius generated around each camera (default 1 = 27 chunks)")
    ap.add_argument("--memory-chunks", type=int, default=2000,
                    help="hot chunk payloads kept in server RAM (default 2000)")
    ap.add_argument("--lnh-chunks", type=int, default=2000,
                    help="chunks kept in GPC LNH as seam constraints (default 2000, "
                         "matching the notebook)")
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
    config = Config(
        host=args.host, port=args.port, password=_read_password(args),
        admin_password=admin_password,
        allow_insecure=args.allow_insecure, trusted_proxy=args.trusted_proxy,
        preset=args.preset, field=args.field, seed=args.seed,
        solidity=args.solidity, attempts=args.attempts,
        view_radius=args.view_radius, memory_chunks=args.memory_chunks,
        lnh_chunks=args.lnh_chunks, db_path=Path(args.db),
        kernel_dir=Path(args.kernel_dir), device=args.device,
        build_kernel=not args.no_build, stats_interval=args.stats_interval,
    )
    log.info("loading world %s/%s seed=%s, db=%s", config.preset, config.field,
             config.seed, config.db_path)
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
