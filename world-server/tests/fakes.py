"""CPU-only fakes for server tests (no GPC, no real tileset samples)."""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from contextlib import asynccontextmanager

import numpy as np
from aiohttp import WSMsgType, web

from world_server.app import create_app
from world_server.config import default_csg_preset_for
from world_server.protocol import unpack_chunk


class FakeTileset:
    palette = {0: (0, 0, 0), 1: (190, 90, 60), 2: (70, 160, 90)}

    def tile_materials(self):
        return np.array([[0] * 8, [1] * 8, [2] * 8], dtype=np.uint8)


class FakeGenerator:
    def __init__(self, lnh_chunks=2000, delay=0.0, fail=(), mode="wfc",
                 format="chunks", csg_preset=None, preset=None,
                 canopy=False, biomes=False):
        self.calls: list[tuple[int, int, int]] = []
        self.lnh: "OrderedDict[tuple[int,int,int], None]" = OrderedDict()
        self.lnh_limit = int(lnh_chunks)
        self.delay = float(delay)
        self.fail = {tuple(c) for c in fail}
        self.seed = 1
        self.format = format
        self.mode = mode
        self.preset = preset
        self.canopy = bool(canopy)
        self.biomes = bool(biomes)
        self.csg_preset = (csg_preset if csg_preset is not None else
                           self._default_csg_preset(format, mode))
        self.reconfigures: list[dict] = []
        self._last_morton_meta: dict = {}

    @staticmethod
    def _default_csg_preset(format, mode):
        if format == "morton":
            return default_csg_preset_for(mode, "morton")
        return "garden"

    def reconfigure(self, tileset, *, seed, field, field_args, attempts, lnh_chunks,
                    mode="wfc", csg_preset=None, format="chunks", preset=None,
                    canopy=False, biomes=False):
        self.lnh.clear()
        self.seed = int(seed)
        self.lnh_limit = int(lnh_chunks)
        self.format = format
        self.mode = mode
        self.preset = preset
        self.canopy = bool(canopy)
        self.biomes = bool(biomes)
        if csg_preset is None:
            csg_preset = self._default_csg_preset(format, mode)
        self.csg_preset = csg_preset
        self._last_morton_meta = {}
        self.reconfigures.append({
            "tileset": tileset, "seed": seed, "field": field,
            "field_args": dict(field_args), "attempts": attempts,
            "lnh_chunks": lnh_chunks, "mode": mode,
            "csg_preset": csg_preset, "format": format,
            "preset": preset, "canopy": self.canopy,
            "biomes": self.biomes,
        })

    def generate(self, coords):
        coords = tuple(int(c) for c in coords)
        self.calls.append(coords)
        if self.delay:
            time.sleep(self.delay)
        if coords in self.fail:
            raise RuntimeError("fake WFC failure")
        if self.format == "wfc-tileset":
            h = hashlib.blake2b(
                repr((coords, self.mode, self.preset, "wfc-tileset")).encode(),
                digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(h, "little"))
            payload = rng.integers(0, 3, size=4096, dtype=np.uint8).tobytes()
            meta = {"mode": self.mode, "format": "wfc-tileset",
                    "preset": self.preset, "tiles": 3,
                    "tolerance": 0, "attempts": 1}
            return payload, meta
        if self.format == "morton":
            if self.mode == "hierarchical":
                h = hashlib.blake2b(
                    repr((coords, self.seed, "morton", self.mode,
                          self.biomes)).encode(),
                    digest_size=8).digest()
                rng = np.random.default_rng(int.from_bytes(h, "little"))
                payload = rng.integers(0, 3, size=4096, dtype=np.uint8).tobytes()
                self.lnh[coords] = None
                self.lnh.move_to_end(coords)
                while len(self.lnh) > self.lnh_limit:
                    self.lnh.popitem(last=False)
                return payload, {"tolerance": 0, "attempts": 1,
                                 "mode": "hierarchical", "format": "morton"}
            h = hashlib.blake2b(
                repr((coords, self.seed, "morton", self.mode,
                      self.csg_preset)).encode(), digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(h, "little"))
            payload = rng.integers(0, 3, size=4096, dtype=np.uint8).tobytes()
            meta = {"tolerance": 0, "attempts": 1, "mode": self.mode,
                    "format": "morton", "csg_preset": self.csg_preset,
                    "emit_total": 64, "final_count": 42, "csg_cycles": 1234}
            self._last_morton_meta = dict(meta)
            return payload, meta
        h = hashlib.blake2b(
            repr((coords, self.seed, self.mode, self.canopy,
                  self.biomes)).encode(),
            digest_size=8).digest()
        rng = np.random.default_rng(int.from_bytes(h, "little"))
        if self.mode == "wfc":
            payload = rng.integers(0, 3, size=512, dtype=np.uint8).tobytes()
        else:
            payload = rng.integers(0, 3, size=4096, dtype=np.uint8).tobytes()
        self.lnh[coords] = None
        self.lnh.move_to_end(coords)
        while len(self.lnh) > self.lnh_limit:
            self.lnh.popitem(last=False)
        return payload, {"tolerance": 0, "attempts": 1, "mode": self.mode}

    def set_lnh_limit(self, lnh_chunks):
        self.lnh_limit = max(1, int(lnh_chunks))
        if self.format == "morton" and self.mode != "hierarchical":
            return
        while len(self.lnh) > self.lnh_limit:
            self.lnh.popitem(last=False)

    def lnh_stats(self):
        if self.format == "wfc-tileset":
            return {"mode": "wfc-tileset", "format": "wfc-tileset",
                    "gallery_mode": self.mode, "tiles": 3,
                    "chunks": 0, "limit": self.lnh_limit, "cells": 0}
        if self.mode == "hierarchical":
            out = {"chunks": len(self.lnh), "limit": self.lnh_limit,
                   "cells": len(self.lnh) * (512 + 64),
                   "mode": "hierarchical"}
            if self.format == "morton":
                out["format"] = "morton"
            return out
        if self.format == "morton":
            meta = self._last_morton_meta
            mode_out = (self.mode if self.mode in (
                "graph", "percolation", "regions") else "morton")
            return {"chunks": 0, "limit": self.lnh_limit, "cells": 0,
                    "mode": mode_out, "format": "morton",
                    "csg_preset": self.csg_preset,
                    "layer_records": int(meta.get("final_count", 0)),
                    "emit_records": int(meta.get("emit_total", 0)),
                    "csg_cycles": int(meta.get("csg_cycles", 0)),
                    "csg_steps": 3}
        out = {"chunks": len(self.lnh), "limit": self.lnh_limit,
               "cells": len(self.lnh) * 512, "mode": self.mode}
        if self.mode != "wfc":
            out.update({"layer_records": 42, "emit_records": 64,
                        "csg_cycles": 1234, "csg_steps": 3,
                        "csg_preset": self.csg_preset})
        if self.mode == "pruned":
            out.update({"prune_cycles": 99, "pruned": 7, "kept": 35})
        return out

    def close(self):
        pass


@asynccontextmanager
async def run_server(config, generator, *, tileset_factory=None, shutdown=None,
                     generator_factory=None):
    if hasattr(generator, "seed"):
        generator.seed = int(config.seed)
    app = create_app(config, generator=generator, tileset=FakeTileset(),
                     tileset_factory=tileset_factory or (lambda name: FakeTileset()),
                     generator_factory=generator_factory,
                     shutdown=shutdown)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=2.0)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", f"ws://127.0.0.1:{port}/ws", app
    finally:
        await runner.cleanup()


class WSClient:
    def __init__(self, ws):
        self.ws = ws
        self.messages: list[tuple[str, object]] = []

    async def send(self, obj):
        await self.ws.send_str(json.dumps(obj))

    async def auth(self, password="secret"):
        await self.send({"type": "auth", "password": password})

    async def receive(self, timeout=5.0):
        msg = await self.ws.receive(timeout=timeout)
        if msg.type == WSMsgType.TEXT:
            item = ("json", json.loads(msg.data))
        elif msg.type == WSMsgType.BINARY:
            item = ("chunk", unpack_chunk(bytes(msg.data)))
        elif msg.type == WSMsgType.CLOSE:
            item = ("close", (msg.data, msg.extra))
        else:
            item = ("other", msg.type)
        self.messages.append(item)
        return item

    async def wait_for(self, predicate, timeout=8.0):
        """Read until predicate(item) is true; return all read items."""
        import asyncio
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        seen = []
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AssertionError(f"timeout waiting; last messages: {seen[-5:]}")
            item = await self.receive(timeout=remaining)
            seen.append(item)
            if predicate(item):
                return seen

    async def collect_until(self, predicate, *, chunks=None, statuses=None,
                            timeout=10.0):
        """Read until predicate(chunks, statuses, last_item); record chunks/statuses."""
        import asyncio
        chunks = [] if chunks is None else chunks
        statuses = [] if statuses is None else statuses
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AssertionError(
                    f"timeout: {len(chunks)} chunks, last statuses {statuses[-3:]}")
            kind, data = await self.receive(timeout=remaining)
            if kind == "chunk":
                chunks.append(data)
            elif kind == "json" and isinstance(data, dict) and data.get("type") == "status":
                statuses.append(data)
            if predicate(chunks, statuses, (kind, data)):
                return chunks, statuses

    async def close(self):
        await self.ws.close()
        if getattr(self, "session", None) is not None:
            await self.session.close()
            self.session = None
