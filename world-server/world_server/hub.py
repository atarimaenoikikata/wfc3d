"""Sessions, per-user views, round-robin scheduling and progress/stat messages.

Everything in this module runs on the asyncio event loop, except the single
``generate_blocking`` call inside the worker thread pool.  Outgoing WebSocket
messages go through a per-session queue so that state changes and the frames
they produce stay in the same order even when ``send`` yields to the loop.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

from wfc3d.tileset import DEFAULT_ENV

from .config import Config
from .protocol import pack_chunk, palette_list, valid_coord
from .settings import apply_patch
from .view import chunks_in_view, normalize_forward

log = logging.getLogger("world_server.hub")


@dataclass(eq=False)
class Session:
    id: str
    ws: object
    role: str = "user"
    outbox: "asyncio.Queue[bytes | str | None]" = field(default_factory=asyncio.Queue)
    writer: asyncio.Task | None = None
    camera: tuple[int, int, int] | None = None
    eye: list[float] | None = None
    forward: tuple[float, float, float] | None = None
    desired: list[tuple[int, int, int]] = field(default_factory=list)
    loaded: set[tuple[int, int, int]] = field(default_factory=set)
    closed: bool = False

    def send_json(self, obj: dict) -> None:
        if not self.closed:
            self.outbox.put_nowait(json.dumps(obj, separators=(",", ":")))

    def send_bytes(self, data: bytes) -> None:
        if not self.closed:
            self.outbox.put_nowait(data)

    async def writer_loop(self) -> None:
        try:
            while True:
                msg = await self.outbox.get()
                if msg is None:
                    return
                if isinstance(msg, bytes):
                    await self.ws.send_bytes(msg)
                else:
                    await self.ws.send_str(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # disconnect or protocol error
            log.debug("session %s writer stopped: %s", self.id[:6], exc)
            self.closed = True
            try:
                await self.ws.close()
            except Exception:
                pass

    async def close(self) -> None:
        self.closed = True
        if self.writer is not None:
            self.writer.cancel()
            try:
                await self.writer
            except (asyncio.CancelledError, Exception):
                pass
            self.writer = None
        try:
            if not self.ws.closed:
                await self.ws.close(code=1001, message=b"server shutting down")
        except Exception:
            pass


class WorldHub:
    def __init__(self, service, config: Config, *, world_palette: list,
                 tileset_factory=None, shutdown_callback=None):
        self.service = service
        self.config = config
        self.world_palette = world_palette
        env = getattr(service.tileset, "env", None) or DEFAULT_ENV
        self.base_env = {k: (list(v) if isinstance(v, (list, tuple)) else v)
                         for k, v in env.items()}
        self.world_env = self._env_for_view(
            self.base_env, config.view_radius, config.view_height)
        self.tileset_factory = tileset_factory
        self.shutdown_callback = shutdown_callback
        self._maintenance = False
        self._admin_busy = False
        self.sessions: "OrderedDict[str, Session]" = OrderedDict()
        self.started_at = time.time()
        self.inflight: tuple[int, int, int] | None = None
        self.inflight_started: float | None = None
        self._job_task: asyncio.Task | None = None
        self._stats_task: asyncio.Task | None = None
        self._closed = False
        # Round-robin cursor: the session served last.  Using an id (not a
        # list index) keeps fairness when sessions join or leave.
        self._last_sid: str | None = None
        self.generated = 0
        self.failed = 0
        self.last_ms: float | None = None
        self.gen_times_ms: deque[float] = deque(maxlen=100)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpc-worker")
        # Disk payload loading runs off the event loop: SQLite on a FUSE mount
        # can take tens of milliseconds per query, which would otherwise freeze
        # HTTP/WebSocket handling for seconds on a camera move.
        self._disk_executor = ThreadPoolExecutor(max_workers=1,
                                                 thread_name_prefix="store-reader")
        self._disk_tasks: set[asyncio.Task] = set()
        self._loading: dict[tuple[int, int, int], int] = {}
        # Chunks already looked up on disk and found absent in this epoch.
        # Without this, every camera turn re-queries SQLite for all queued
        # chunks (and temporarily removes them from the pending placeholders).
        self._disk_missing: set[tuple[int, int, int]] = set()
        self._epoch = 0

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        if self._stats_task is None:
            self._stats_task = asyncio.create_task(self._stats_loop())

    async def close(self) -> None:
        self._closed = True
        if self._stats_task is not None:
            self._stats_task.cancel()
            try:
                await self._stats_task
            except (asyncio.CancelledError, Exception):
                pass
            self._stats_task = None
        for s in list(self.sessions.values()):
            await s.close()
        self.sessions.clear()
        if self._job_task is not None:
            try:
                await self._job_task
            except (asyncio.CancelledError, Exception):
                pass
            self._job_task = None
        for task in list(self._disk_tasks):
            task.cancel()
        if self._disk_tasks:
            await asyncio.gather(*self._disk_tasks, return_exceptions=True)
        self._disk_tasks.clear()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self._disk_executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _env_for_view(base_env: dict, view_radius: float,
                      view_height: float) -> dict:
        """Ensure the browser draws/fogs at least out to the view cylinder.

        The server view radius/height are in chunks while the viewer's cull
        distance is a chunk count from the camera and fog distances are in
        world units.  The farthest cylinder corner is
        ``sqrt(2 * view_radius² + view_height²)`` away in 3D, so account for
        that diagonal.  Keep the preset's atmosphere for small views, but
        expand drawDistance/fogFar when the admin raises either limit.
        """
        env = {k: (list(v) if isinstance(v, (list, tuple)) else v)
               for k, v in base_env.items()}
        need = math.sqrt(2.0 * float(view_radius) ** 2 +
                         float(view_height) ** 2) + 2.0
        dd = env.get("drawDistance")
        if isinstance(dd, (int, float)) and not isinstance(dd, bool):
            env["drawDistance"] = max(float(dd), need)
        else:
            env["drawDistance"] = need
        voxel_scale = env.get("voxelScale", 1.0)
        try:
            voxel_scale = float(voxel_scale)
        except (TypeError, ValueError):
            voxel_scale = 1.0
        if not (voxel_scale > 0):
            voxel_scale = 1.0
        min_fog_far = need * 16.0 * voxel_scale
        fog_far = env.get("fogFar")
        if isinstance(fog_far, (int, float)) and not isinstance(fog_far, bool):
            env["fogFar"] = max(float(fog_far), min_fog_far)
        else:
            env["fogFar"] = min_fog_far
        return env

    # -- sessions -----------------------------------------------------------
    def add_session(self, ws, role: str = "user") -> Session:
        sid = secrets.token_urlsafe(12)
        s = Session(sid, ws, role=role)
        self.sessions[sid] = s
        s.writer = asyncio.create_task(s.writer_loop())
        return s

    def remove_session(self, session: Session) -> None:
        self.sessions.pop(session.id, None)
        session.closed = True
        if session.writer is not None:
            session.writer.cancel()
            session.writer = None
        if not self._closed:
            self.broadcast_status()

    def welcome_payload(self, session: Session, *, reset: bool = False) -> dict:
        payload = {
            "type": "welcome",
            "protocol": 1,
            "role": session.role,
            "admin": session.role == "admin",
            "world": self.config.public_world(),
            "palette": self.world_palette,
            "env": self.world_env,
        }
        if reset:
            payload["reset"] = True
        return payload

    def send_welcome(self, session: Session) -> None:
        session.send_json(self.welcome_payload(session))
        session.send_json(self.stats_payload())

    # -- client messages ----------------------------------------------------
    def handle_message(self, session: Session, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except (TypeError, ValueError):
            session.send_json({"type": "error", "message": "invalid JSON message"})
            return
        if not isinstance(msg, dict):
            session.send_json({"type": "error", "message": "message must be an object"})
            return
        kind = msg.get("type")
        if kind == "camera":
            chunk = msg.get("chunk")
            if not valid_coord(chunk):
                session.send_json({"type": "error", "message": "invalid camera chunk"})
                return
            eye = msg.get("eye")
            if isinstance(eye, list) and len(eye) == 3 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                and v == v and abs(v) != float("inf") for v in eye
            ):
                session.eye = [float(v) for v in eye]
            forward = normalize_forward(msg.get("forward"))
            self.on_camera(session, tuple(int(v) for v in chunk), forward=forward)
        elif kind == "admin":
            self._handle_admin(session, msg)
        elif kind == "ping":
            session.send_json({"type": "pong"})
        else:
            session.send_json({"type": "error", "message": f"unknown message type {kind!r}"})

    # -- admin actions ------------------------------------------------------
    def _admin_result(self, session: Session, action, ok: bool, *,
                      message: str | None = None, error: str | None = None) -> None:
        payload = {"type": "admin_result", "action": action, "ok": ok}
        if message is not None:
            payload["message"] = message
        if error is not None:
            payload["error"] = error
        session.send_json(payload)

    def _handle_admin(self, session: Session, msg: dict) -> None:
        action = msg.get("action")
        if session.role != "admin":
            self._admin_result(session, action, False, error="admin password required")
            return
        if self._closed:
            return
        if action == "shutdown":
            if self._admin_busy:
                self._admin_result(session, action, False,
                                   error="another admin operation is in progress")
                return
            self._admin_busy = True
            self._maintenance = True
            self._admin_result(session, action, True, message="Shutting down.")
            for s in self.sessions.values():
                if not s.closed:
                    s.send_json({"type": "server_shutdown",
                                 "message": "The server is shutting down."})
            loop = asyncio.get_running_loop()
            loop.call_later(0.3, self._call_shutdown)
            return
        if action not in ("reset_world", "set_settings"):
            self._admin_result(session, action, False, error="unknown admin action")
            return
        if self._admin_busy:
            self._admin_result(session, action, False,
                               error="another admin operation is in progress")
            return
        force_reset = False
        if action == "set_settings":
            raw_reset = msg.get("reset", False)
            if not isinstance(raw_reset, bool):
                self._admin_result(session, action, False,
                                   error="reset must be a boolean")
                return
            force_reset = raw_reset
        try:
            if action == "set_settings":
                new_config = apply_patch(self.config, msg.get("settings"))
            else:
                new_config = replace(self.config)
        except ValueError as exc:
            self._admin_result(session, action, False, error=str(exc))
            return
        self._admin_busy = True
        self._maintenance = True
        self.broadcast_status()
        if (action == "set_settings" and not force_reset
                and new_config.world_identity() == self.config.world_identity()):
            # Only view/storage limits changed: keep the canonical world,
            # chunks, caches and LNH contents, and update live.
            asyncio.create_task(self._apply_live_settings(session, action, new_config))
        else:
            asyncio.create_task(self._apply_world_reset(session, action, new_config))

    def _call_shutdown(self) -> None:
        if self.shutdown_callback is None:
            log.warning("shutdown requested but no shutdown callback is configured")
            return
        try:
            self.shutdown_callback()
        except Exception:
            log.exception("shutdown callback failed")

    async def _apply_live_settings(self, session: Session, action: str,
                                   new_config: Config) -> None:
        """Apply runtime-only settings without resetting the world."""
        old_config = self.config
        try:
            if new_config.lnh_chunks != old_config.lnh_chunks:
                # The GPC generator is owned by the single worker thread; let
                # any in-flight chunk finish before changing its LNH limit.
                if self._job_task is not None:
                    try:
                        await self._job_task
                    except (asyncio.CancelledError, Exception):
                        pass
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    self.executor, self.service.set_lnh_limit_blocking,
                    int(new_config.lnh_chunks),
                )
            self.service.apply_runtime_config(new_config)
        except Exception as exc:
            log.exception("admin %s failed", action)
            self._admin_busy = False
            self._maintenance = False
            self._admin_result(session, action, False,
                               error=str(exc) or exc.__class__.__name__)
            self.broadcast_status()
            self.schedule()
            return

        self.config = new_config
        view_changed = (new_config.view_radius != old_config.view_radius or
                        new_config.view_height != old_config.view_height)
        if view_changed:
            self.world_env = self._env_for_view(
                self.base_env, new_config.view_radius, new_config.view_height)
            for s in list(self.sessions.values()):
                if not s.closed and s.camera is not None:
                    self._refresh_view(s)
        self._admin_busy = False
        self._maintenance = False
        self._admin_result(session, action, True,
                           message="Settings applied without resetting the world.")
        world = self.config.public_world()
        for s in self.sessions.values():
            if not s.closed:
                update = {"type": "world_update", "world": world}
                if view_changed:
                    update["env"] = self.world_env
                s.send_json(update)
        self.broadcast_status()
        self.broadcast_stats()
        self.schedule()

    async def _apply_world_reset(self, session: Session, action: str,
                                 new_config: Config) -> None:
        loop = asyncio.get_running_loop()
        try:
            # A chunk already on the GPC cannot be cancelled; let it finish
            # (and be stored in the old world) before clearing everything.
            if self._job_task is not None:
                try:
                    await self._job_task
                except (asyncio.CancelledError, Exception):
                    pass
            # Any disk load still in flight belongs to the old world.
            self._epoch += 1
            self._loading.clear()
            self._disk_missing.clear()
            await loop.run_in_executor(
                self.executor, self.service.reset_blocking,
                new_config, self.tileset_factory,
            )
        except Exception as exc:
            log.exception("admin %s failed", action)
            self._admin_busy = False
            self._maintenance = False
            self._admin_result(session, action, False,
                               error=str(exc) or exc.__class__.__name__)
            self.broadcast_status()
            self.schedule()
            return

        self.config = new_config
        self.world_palette = palette_list(self.service.tileset.palette)
        env = getattr(self.service.tileset, "env", None) or DEFAULT_ENV
        self.base_env = {k: (list(v) if isinstance(v, (list, tuple)) else v)
                         for k, v in env.items()}
        self.world_env = self._env_for_view(
            self.base_env, new_config.view_radius, new_config.view_height)
        self.generated = 0
        self.failed = 0
        self.last_ms = None
        self.gen_times_ms.clear()
        self._last_sid = None
        self.inflight = None
        self.inflight_started = None
        self._job_task = None
        # Every client clears its view and resubscribes on the new welcome.
        for s in self.sessions.values():
            if s.closed:
                continue
            s.loaded.clear()
            s.desired = []
            s.camera = None
            s.forward = None
        self._admin_busy = False
        self._maintenance = False
        if action == "set_settings":
            message = "Settings applied; world reset."
        else:
            message = "World reset."
        self._admin_result(session, action, True, message=message)
        for s in self.sessions.values():
            if not s.closed:
                s.send_json(self.welcome_payload(s, reset=True))
        self.broadcast_status()
        self.broadcast_stats()

    # -- per-user view ------------------------------------------------------
    def _refresh_view(self, session: Session) -> None:
        """Recompute the desired view around the session's current camera.

        RAM-cache hits are sent immediately; cache misses are loaded from disk
        in a background executor (batched) so the event loop never blocks on
        SQLite.  Chunks absent from disk stay in ``desired`` and are generated
        by the normal scheduler once the disk lookup finishes.
        """
        if session.camera is None:
            return
        desired = chunks_in_view(session.camera, self.config.view_radius,
                                 self.config.view_height,
                                 forward=session.forward)
        desired_set = set(desired)
        removed = [c for c in session.loaded if c not in desired_set]
        for c in removed:
            session.loaded.discard(c)
        if removed:
            session.send_json({"type": "remove",
                               "chunks": [list(c) for c in sorted(removed)]})
        session.desired = desired
        to_load = []
        for c in desired:
            if c in session.loaded:
                continue
            payload = self.service.get_cached_payload(c)
            if payload is not None:
                self._send_chunk(session, c, payload)
            elif c not in self._loading and c not in self._disk_missing:
                to_load.append(c)
        if to_load:
            self.service.note_misses(len(to_load))
            self._schedule_disk_load(to_load)

    def _schedule_disk_load(self, coords) -> None:
        epoch = self._epoch
        to_load = []
        for c in coords:
            if self._loading.get(c) == epoch:
                continue
            self._loading[c] = epoch
            to_load.append(c)
        if not to_load:
            return
        task = asyncio.create_task(self._load_disk(to_load, epoch))
        self._disk_tasks.add(task)
        task.add_done_callback(self._disk_tasks.discard)

    async def _load_disk(self, coords, epoch: int) -> None:
        loop = asyncio.get_running_loop()
        found: dict[tuple[int, int, int], bytes] = {}
        ok = True
        try:
            found = await loop.run_in_executor(
                self._disk_executor, self.service.load_payloads_blocking, coords
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            ok = False
            log.exception("disk load failed for %d chunk(s)", len(coords))
        finally:
            for c in coords:
                if self._loading.get(c) == epoch:
                    self._loading.pop(c, None)
        if self._closed or epoch != self._epoch:
            return
        if ok:
            for c in coords:
                if c not in found:
                    self._disk_missing.add(c)
        for c, payload in found.items():
            self._disk_missing.discard(c)
            self.service.cache_put(c, payload)
            for s in self.sessions.values():
                if not s.closed and c in s.desired and c not in s.loaded:
                    self._send_chunk(s, c, payload)
        self.broadcast_status()
        self.schedule()

    def on_camera(self, session: Session, chunk: tuple[int, int, int],
                  forward=None) -> None:
        if session.closed or self._maintenance:
            return
        changed = chunk != session.camera
        if changed:
            session.camera = chunk
        direction_changed = False
        if forward is not None:
            if session.forward is None or sum(
                    a * b for a, b in zip(session.forward, forward)) < 0.98:
                direction_changed = True
            session.forward = forward
        if changed or direction_changed:
            # Turning inside the same chunk also reorders the pending queue so
            # front-facing chunks are generated before ones behind the camera.
            self._refresh_view(session)
        self.broadcast_status()
        self.schedule()

    def _send_chunk(self, session: Session, coords, payload: bytes) -> None:
        if session.closed or coords in session.loaded:
            return
        session.loaded.add(coords)
        session.send_bytes(pack_chunk(coords[0], coords[1], coords[2], payload))

    # -- scheduler ----------------------------------------------------------
    def _pending_coords(self, session: Session, now: float) -> list[tuple[int, int, int]]:
        # Disk loads are still pending from the client's point of view: keep
        # them in the status/placeholder list so it doesn't blink when the
        # view is refreshed or the queue order changes.
        return [
            c for c in session.desired
            if c not in session.loaded and not self.service.failed_recent(c, now)
        ]

    def _pending(self, session: Session, now: float) -> int:
        return len(self._pending_coords(session, now))

    def _queue_coords(self, now: float) -> set[tuple[int, int, int]]:
        out: set[tuple[int, int, int]] = set()
        for s in self.sessions.values():
            if s.closed:
                continue
            for c in s.desired:
                if c in s.loaded or c == self.inflight or c in self._loading:
                    continue
                if self.service.failed_recent(c, now):
                    continue
                out.add(c)
        return out

    def status_payload(self, session: Session, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        pending = self._pending_coords(session, now)
        return {
            "type": "status",
            "busy": self.inflight is not None,
            "current": list(self.inflight) if self.inflight is not None else None,
            "started": self.inflight_started,
            "pending": len(pending),
            "pending_chunks": [list(c) for c in pending],
            "queue": len(self._queue_coords(now)),
            "generated": self.generated,
            "failed": self.failed,
        }

    def broadcast_status(self) -> None:
        if self._closed:
            return
        now = time.time()
        queue = len(self._queue_coords(now))
        for s in self.sessions.values():
            if s.closed:
                continue
            payload = self.status_payload(s, now)
            payload["queue"] = queue
            s.send_json(payload)

    def generation_averages_ms(self) -> dict[str, float | None]:
        """Running average generation time over the last 10/25/100 chunks."""
        out: dict[str, float | None] = {}
        for window in (10, 25, 100):
            values = list(self.gen_times_ms)[-window:]
            out[str(window)] = sum(values) / len(values) if values else None
        return out

    def stats_payload(self) -> dict:
        now = time.time()
        return {
            "type": "stats",
            "server": {
                "uptime": max(0.0, now - self.started_at),
                "sessions": sum(1 for s in self.sessions.values() if not s.closed),
            },
            "memory": self.service.memory_stats(),
            "storage": self.service.storage_stats(),
            "lnh": self.service.lnh_stats(),
            "generation": {
                "busy": self.inflight is not None,
                "current": list(self.inflight) if self.inflight is not None else None,
                "started": self.inflight_started,
                "queue": len(self._queue_coords(now)),
                "generated": self.generated,
                "failed": self.failed,
                "last_ms": self.last_ms,
                "avg_ms": self.generation_averages_ms(),
                "last_error": self.service.last_error,
            },
        }

    def broadcast_stats(self) -> None:
        if self._closed or not self.sessions:
            return
        payload = self.stats_payload()
        for s in self.sessions.values():
            if not s.closed:
                s.send_json(payload)

    async def _stats_loop(self) -> None:
        interval = max(0.05, float(self.config.stats_interval))
        try:
            while not self._closed:
                await asyncio.sleep(interval)
                self.broadcast_stats()
        except asyncio.CancelledError:
            raise

    def _pick_job(self, now: float):
        """Pick the next missing chunk, one job per session per round."""
        ids = [sid for sid, s in self.sessions.items() if not s.closed]
        n = len(ids)
        if n == 0:
            return None
        start = (ids.index(self._last_sid) + 1) % n if self._last_sid in ids else 0
        for off in range(n):
            idx = (start + off) % n
            s = self.sessions[ids[idx]]
            for c in s.desired:
                if c in s.loaded or c == self.inflight or c in self._loading:
                    continue
                if self.service.failed_recent(c, now):
                    continue
                self._last_sid = s.id
                return s, c
        return None

    def schedule(self) -> None:
        if (self._closed or self._maintenance or self.inflight is not None
                or self._job_task is not None):
            return
        pick = self._pick_job(time.time())
        if pick is None:
            return
        _session, coords = pick
        self.inflight = coords
        self.inflight_started = time.time()
        self.broadcast_status()
        self._job_task = asyncio.create_task(self._run_job(coords))

    async def _run_job(self, coords: tuple[int, int, int]) -> None:
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        try:
            tiles = await loop.run_in_executor(
                self.executor, self.service.generate_blocking, coords
            )
            payload = self.service.payload_from_tiles(tiles, coords)
        except Exception as exc:
            self.inflight = None
            self.inflight_started = None
            self._job_task = None
            self.failed += 1
            message = str(exc) or exc.__class__.__name__
            log.warning("chunk %s failed: %s", coords, message)
            self.service.mark_failed(coords, message)
            for s in self.sessions.values():
                if not s.closed and coords in s.desired:
                    s.send_json({"type": "chunk_error", "chunk": list(coords),
                                 "message": message})
            self.broadcast_status()
            self.schedule()
            return

        self.service.cache_put(coords, payload)
        self._disk_missing.discard(coords)
        self.service.clear_failed(coords)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.gen_times_ms.append(self.last_ms)
        self.generated += 1
        self.inflight = None
        self.inflight_started = None
        self._job_task = None
        for s in self.sessions.values():
            if not s.closed and coords in s.desired and coords not in s.loaded:
                self._send_chunk(s, coords, payload)
        self.broadcast_status()
        self.schedule()
