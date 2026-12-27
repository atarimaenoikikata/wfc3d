"""aiohttp application: static page, WebSocket endpoint and first-message auth."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from .config import Config
from .hub import WorldHub
from .protocol import (CLOSE_AUTH_FAILED, CLOSE_AUTH_TIMEOUT, CLOSE_BAD_REQUEST,
                       CLOSE_RATE_LIMITED, palette_list)
from .service import ChunkService
from .store import ChunkStore, MemoryStore

log = logging.getLogger("world_server.app")

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
STATIC_DIR = SERVER_DIR / "static"
VIEWER_JS = HERE.parents[1] / "wfc3d" / "static" / "viewer.js"
STATIC_FILES = {"app.js", "main.js", "style.css"}

CONFIG_KEY = web.AppKey("config", Config)
SERVICE_KEY = web.AppKey("service", ChunkService)
HUB_KEY = web.AppKey("hub", WorldHub)


class AuthRateLimiter:
    """Per-IP failed-password limiter (in memory, single server process)."""

    def __init__(self, max_failures: int = 5, window: float = 60.0,
                 lockout: float = 60.0):
        self.max_failures = max(1, int(max_failures))
        self.window = float(window)
        self.lockout = float(lockout)
        self._failures: dict[str, deque[float]] = {}
        self._locked_until: dict[str, float] = {}

    def retry_after(self, ip: str, now: float | None = None) -> float:
        now = time.time() if now is None else now
        until = self._locked_until.get(ip, 0.0)
        if until > now:
            return until - now
        self._locked_until.pop(ip, None)
        return 0.0

    def fail(self, ip: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        q = self._failures.setdefault(ip, deque())
        while q and now - q[0] > self.window:
            q.popleft()
        q.append(now)
        if len(q) >= self.max_failures:
            self._locked_until[ip] = now + self.lockout
            q.clear()

    def success(self, ip: str) -> None:
        self._failures.pop(ip, None)
        self._locked_until.pop(ip, None)


LIMITER_KEY = web.AppKey("limiter", AuthRateLimiter)


def _transport_is_tls(request: web.Request, config: Config) -> bool:
    if request.scheme == "https":
        return True
    if config.trusted_proxy:
        proto = request.headers.get("X-Forwarded-Proto", "")
        proto = proto.split(",")[0].strip().lower()
        if proto:
            return proto == "https"
    return False


def _origin_ok(request: web.Request) -> bool:
    origin = request.headers.get("Origin")
    if not origin:
        return True  # non-browser clients (tests, scripts)
    try:
        host = urlsplit(origin).netloc.lower()
    except ValueError:
        return False
    return bool(host) and host == request.headers.get("Host", "").lower()


def _client_ip(request: web.Request, config: Config) -> str:
    if config.trusted_proxy:
        xff = request.headers.get("X-Forwarded-For", "")
        if xff:
            return xff.split(",")[0].strip()
    return request.remote or "unknown"


def _security_headers(resp: web.StreamResponse) -> None:
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; connect-src 'self' ws: wss:; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self'",
    )


@web.middleware
async def security_headers(request: web.Request, handler):
    resp = await handler(request)
    # The WebSocket handshake response is already prepared by the time the
    # handler returns; its headers cannot be changed any more.
    if request.path != "/ws":
        _security_headers(resp)
    return resp


def _default_shutdown() -> None:
    """Stop ``web.run_app`` gracefully (its SIGTERM handler raises GracefulExit)."""
    import os
    import signal
    os.kill(os.getpid(), signal.SIGTERM)


def build_generator(config: Config, tileset):
    """Construct the generator class that serves ``config.format``."""
    if config.format == "wfc-tileset":
        from .tileset_gallery import TilesetGalleryGenerator

        return TilesetGalleryGenerator(
            tileset,
            seed=config.seed,
            field=config.field,
            field_args=config.field_args,
            attempts=config.attempts,
            lnh_chunks=config.lnh_chunks,
            mode=config.mode,
            csg_preset=config.csg_preset,
            format=config.format,
            preset=config.preset,
        )
    from .generator import GpcGenerator

    return GpcGenerator(
        tileset,
        kernel_dir=config.kernel_dir,
        device=config.device,
        build=config.build_kernel,
        seed=config.seed,
        field=config.field,
        field_args=config.field_args,
        canopy=config.canopy,
        biomes=config.biomes,
        attempts=config.attempts,
        lnh_chunks=config.lnh_chunks,
        mode=config.mode,
        csg_preset=config.csg_preset,
        format=config.format,
        preset=config.preset,
    )


def create_app(config: Config, *, generator=None, tileset=None,
               tileset_factory=None, generator_factory=None,
               shutdown=None) -> web.Application:
    """Build the application.  Tests pass a fake generator and tileset."""
    if tileset_factory is None:
        from wfc3d.tileset import get as get_tileset
        tileset_factory = get_tileset
    if generator is None and generator_factory is None:
        generator_factory = build_generator
    if generator is None:
        if tileset is None:
            tileset = tileset_factory(config.preset)
        generator = generator_factory(config, tileset)
    if tileset is None:
        raise ValueError("tileset is required when a generator is supplied")

    if config.ephemeral:
        store = MemoryStore()
    else:
        store = ChunkStore(config.db_path, config.world_identity(),
                           settings=config.persisted_settings())
    try:
        service = ChunkService(
            store, generator, tileset,
            memory_chunks=config.memory_chunks,
            failure_cooldown=config.failure_cooldown,
            generator_factory=generator_factory,
        )
    except Exception:
        store.close()
        raise

    palette = palette_list(tileset.palette)
    hub = WorldHub(service, config, world_palette=palette,
                   tileset_factory=tileset_factory,
                   shutdown_callback=shutdown or _default_shutdown)
    limiter = AuthRateLimiter(config.auth_max_failures, config.auth_window,
                              config.auth_lockout)
    app = web.Application(middlewares=[security_headers])
    app[CONFIG_KEY] = config
    app[SERVICE_KEY] = service
    app[HUB_KEY] = hub
    app[LIMITER_KEY] = limiter

    async def on_startup(_app):
        hub.start()

    async def on_shutdown(_app):
        log.info("shutting down gracefully...")

    async def on_cleanup(_app):
        await hub.close()
        service.close()

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)

    async def index(_request):
        resp = web.FileResponse(STATIC_DIR / "index.html",
                                headers={"Cache-Control": "no-store"})
        return resp

    async def viewer_js(_request):
        return web.FileResponse(VIEWER_JS, headers={"Cache-Control": "no-store"})

    async def static_file(request):
        name = request.match_info.get("name", "")
        if name not in STATIC_FILES:
            raise web.HTTPNotFound()
        return web.FileResponse(STATIC_DIR / name, headers={"Cache-Control": "no-store"})

    async def healthz(_request):
        return web.json_response({"ok": True, "service": "wfc-world-server"})

    async def websocket(request):
        if not config.allow_insecure and not _transport_is_tls(request, config):
            return web.Response(
                status=403, content_type="text/plain",
                text="Authentication requires TLS. Put the server behind a TLS "
                     "reverse proxy (with --trusted-proxy), or start it with "
                     "--allow-insecure for local/LAN use.",
            )
        if not _origin_ok(request):
            return web.Response(status=403, content_type="text/plain",
                                text="cross-origin WebSocket refused")

        ip = _client_ip(request, config)
        ws = web.WebSocketResponse(heartbeat=30.0, max_msg_size=16 * 1024)
        await ws.prepare(request)

        async def reject(code: int, message: str) -> None:
            try:
                await ws.send_str(json.dumps({"type": "auth_error", "message": message}))
                await ws.close(code=code, message=b"auth")
            except Exception:
                pass

        retry = limiter.retry_after(ip)
        if retry > 0:
            await reject(CLOSE_RATE_LIMITED,
                         f"Too many failed attempts. Try again in {int(retry) + 1}s.")
            return ws

        try:
            first = await asyncio.wait_for(ws.receive(), timeout=config.auth_timeout)
        except asyncio.TimeoutError:
            await reject(CLOSE_AUTH_TIMEOUT, "Authentication timed out.")
            return ws

        if first.type != WSMsgType.TEXT:
            await reject(CLOSE_BAD_REQUEST, "The first message must be an auth message.")
            return ws
        try:
            msg = json.loads(first.data)
        except (TypeError, ValueError):
            await reject(CLOSE_BAD_REQUEST, "Invalid auth message.")
            return ws
        if (not isinstance(msg, dict) or msg.get("type") != "auth"
                or not isinstance(msg.get("password"), str)):
            await reject(CLOSE_BAD_REQUEST, "The first message must be an auth message.")
            return ws

        supplied = msg["password"].encode("utf-8")
        expected = config.password.encode("utf-8")
        admin_expected = config.admin_password.encode("utf-8")
        is_admin = bool(config.admin_password) and hmac.compare_digest(supplied, admin_expected)
        is_user = hmac.compare_digest(supplied, expected)
        if not is_admin and not is_user:
            limiter.fail(ip)
            log.warning("failed login from %s", ip)
            await reject(CLOSE_AUTH_FAILED, "Incorrect password.")
            return ws

        limiter.success(ip)
        role = "admin" if is_admin else "user"
        session = hub.add_session(ws, role=role)
        hub.send_welcome(session)
        try:
            async for incoming in ws:
                if incoming.type == WSMsgType.TEXT:
                    hub.handle_message(session, incoming.data)
                elif incoming.type == WSMsgType.ERROR:
                    break
        finally:
            hub.remove_session(session)
        return ws

    app.router.add_get("/", index)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/viewer.js", viewer_js)
    app.router.add_get("/static/{name}", static_file)
    app.router.add_get("/ws", websocket)
    return app
