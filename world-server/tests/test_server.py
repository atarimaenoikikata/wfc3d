import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path

import aiohttp
from aiohttp import WSMsgType, WSServerHandshakeError

from tests.fakes import FakeGenerator, WSClient, run_server
from world_server.app import HUB_KEY, SERVICE_KEY
from world_server.config import Config, resolve_world_settings
from world_server.protocol import (CLOSE_AUTH_FAILED, CLOSE_AUTH_TIMEOUT,
                                   CLOSE_BAD_REQUEST, CLOSE_RATE_LIMITED)
from world_server.store import read_world_meta
from world_server.view import chunks_in_view


def make_config(tmpdir, **kw):
    if "view_height" not in kw:
        kw["view_height"] = kw.get("view_radius", 0)
    base = dict(
        password="secret", admin_password="admin", allow_insecure=True,
        ephemeral=False, preset="caves", mode="wfc", csg_preset="garden",
        db_path=Path(tmpdir) / "world.sqlite3",
        view_radius=0, stats_interval=0.05, failure_cooldown=30.0,
        memory_chunks=2000, lnh_chunks=2000,
    )
    base.update(kw)
    return Config(**base)


async def connect(url, password="secret", **kw):
    session = aiohttp.ClientSession()
    ws = await session.ws_connect(url, **kw)
    client = WSClient(ws)
    client.session = session
    if password is not None:
        await client.auth(password)
    return client


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_and_auth_flow(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, auth_timeout=0.15, auth_max_failures=2,
                              auth_lockout=5.0)
            async with run_server(cfg, FakeGenerator()) as (http, ws_url, _app):
                async with aiohttp.ClientSession() as s:
                    async with s.get(http + "/") as r:
                        self.assertEqual(r.status, 200)
                        text = await r.text()
                        self.assertIn("WFC world", text)
                        # Client asset paths are relative so the page can be
                        # mounted under a subpath by a reverse proxy.
                        self.assertIn('href="static/style.css"', text)
                        self.assertIn('src="viewer.js"', text)
                        self.assertIn('src="static/app.js"', text)
                        self.assertIn('src="static/main.js"', text)
                        self.assertIn('id="copy-location"', text)
                        self.assertIn('id="goto-location"', text)
                        self.assertIn('id="horizontal-move"', text)
                        self.assertIn('id="admin-view-radius"', text)
                        self.assertIn('id="admin-view-height"', text)
                        self.assertIn('id="goto-modal"', text)
                        # Location buttons live in the normal viewport panel,
                        # not inside the admin-only panel.
                        self.assertLess(text.index('id="location-actions"'),
                                        text.index('id="admin-panel"'))
                        self.assertNotIn('="/', text)
                    async with s.get(http + "/healthz") as r:
                        self.assertEqual((await r.json())["ok"], True)
                    async with s.get(http + "/static/app.js") as r:
                        self.assertEqual(r.status, 200)
                        self.assertIn("createController", await r.text())
                    async with s.get(http + "/static/secret.txt") as r:
                        self.assertEqual(r.status, 404)
                    async with s.get(http + "/viewer.js") as r:
                        self.assertEqual(r.status, 200)
                        self.assertIn("createViewer", await r.text())

                # First message must be auth.
                c = await connect(ws_url, password=None)
                await c.send({"type": "camera", "chunk": [0, 0, 0]})
                seen = await c.wait_for(lambda it: it[0] == "close")
                self.assertEqual(seen[0][1]["type"], "auth_error")
                self.assertEqual(seen[-1][1][0], CLOSE_BAD_REQUEST)
                self.assertFalse(any(k == "chunk" for k, _ in seen))
                await c.session.close()

                # Silent socket times out before receiving any data.
                c = await connect(ws_url, password=None)
                seen = await c.wait_for(lambda it: it[0] == "close", timeout=3)
                self.assertEqual(seen[0][1]["type"], "auth_error")
                self.assertEqual(seen[-1][1][0], CLOSE_AUTH_TIMEOUT)
                await c.session.close()

                # Wrong password, then rate limit.
                for expected_code in (CLOSE_AUTH_FAILED, CLOSE_AUTH_FAILED):
                    c = await connect(ws_url, password="wrong")
                    seen = await c.wait_for(lambda it: it[0] == "close")
                    self.assertEqual(seen[0][1]["type"], "auth_error")
                    self.assertEqual(seen[-1][1][0], expected_code)
                    self.assertFalse(any(k == "chunk" for k, _ in seen))
                    await c.session.close()
                c = await connect(ws_url, password="secret")
                seen = await c.wait_for(lambda it: it[0] == "close")
                self.assertEqual(seen[-1][1][0], CLOSE_RATE_LIMITED)
                await c.session.close()

    async def test_tls_gate_and_trusted_proxy(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, allow_insecure=False, trusted_proxy=False)
            async with run_server(cfg, FakeGenerator()) as (_http, ws_url, _app):
                async with aiohttp.ClientSession() as s:
                    with self.assertRaises(WSServerHandshakeError) as cm:
                        await s.ws_connect(ws_url)
                    self.assertEqual(cm.exception.status, 403)
                    # Behind a TLS-terminating proxy that sets X-Forwarded-Proto.
                    cfg.trusted_proxy = True
                    ws = await s.ws_connect(ws_url, headers={"X-Forwarded-Proto": "https"})
                    c = WSClient(ws)
                    await c.auth()
                    seen = await c.wait_for(
                        lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                    self.assertEqual(seen[-1][1]["world"]["preset"], "caves")
                    await c.close()

    async def test_view_loading_stats_cache_and_disk(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=1.75, memory_chunks=30, lnh_chunks=3)
            gen = FakeGenerator(lnh_chunks=3, delay=0.003)
            region = set(chunks_in_view((0, 0, 0), 1.75, 1.75))
            self.assertEqual(len(region), 27)
            async with run_server(cfg, gen) as (_http, ws_url, _app):
                a = await connect(ws_url)
                seen = await a.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["palette"][1], [190, 90, 60])
                await a.send({"type": "camera", "chunk": [0, 0, 0], "eye": [8, 26, 8]})

                chunks, statuses = await a.collect_until(
                    lambda chunks, statuses, last: (
                        len(chunks) == 27
                        and statuses and statuses[-1]["pending"] == 0
                        and statuses[-1]["busy"] is False
                    )
                )
                got = {c[0] for c in chunks}
                self.assertEqual(got, region)
                self.assertTrue(all(len(c[1]) == 4096 for c in chunks))
                # The loading indicator can name the chunk the GPC is solving.
                busy = [s for s in statuses if s["busy"]]
                self.assertTrue(busy)
                self.assertEqual(busy[0]["current"], [0, 0, 0])
                self.assertGreater(busy[0]["pending"], 0)
                self.assertEqual(len(busy[0]["pending_chunks"]), busy[0]["pending"])
                self.assertIn([0, 0, 0], busy[0]["pending_chunks"])
                self.assertEqual(len(gen.calls), 27)
                self.assertEqual(set(gen.calls), region)

                # Stats eventually show bounded RAM/LNH and all 27 chunks on disk.
                stats_seen = await a.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "stats"
                                and it[1]["storage"]["chunks"] == 27),
                    timeout=3,
                )
                st = stats_seen[-1][1]
                self.assertEqual(st["memory"]["chunks"], 27)
                self.assertEqual(st["memory"]["limit"], 30)
                self.assertEqual(st["memory"]["evictions"], 0)
                self.assertEqual(st["memory"]["hits"], 0)
                self.assertEqual(st["storage"]["mode"], "disk")
                self.assertEqual(st["storage"]["chunks"], 27)
                self.assertGreater(st["storage"]["bytes"], 0)
                self.assertIn("db_bytes", st["storage"])
                self.assertIn("wal_bytes", st["storage"])
                self.assertNotIn("disk", st)
                self.assertLessEqual(st["lnh"]["chunks"], 3)
                self.assertEqual(st["lnh"]["limit"], 3)
                self.assertEqual(st["generation"]["generated"], 27)
                avg = st["generation"]["avg_ms"]
                self.assertEqual(set(avg), {"10", "25", "100"})
                for value in avg.values():
                    self.assertGreater(value, 0.0)
                self.assertEqual(st["server"]["sessions"], 1)

                # A second user at the same place gets everything from cache/disk.
                b = await connect(ws_url)
                await b.wait_for(lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await b.send({"type": "camera", "chunk": [0, 0, 0]})
                bchunks, bstat = await b.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 27 and statuses
                    and statuses[-1]["pending"] == 0
                )
                self.assertEqual({c[0] for c in bchunks}, region)
                self.assertEqual(len(gen.calls), 27)
                # B's view was served from the hot RAM cache.
                hit_seen = await b.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "stats"
                                and it[1]["memory"]["hits"] >= 27),
                    timeout=3,
                )
                self.assertEqual(hit_seen[-1][1]["server"]["sessions"], 2)

                # Moving away removes old client chunks and generates a new region.
                await a.send({"type": "camera", "chunk": [10, 0, 0]})
                removed = set()
                achunks, astat = [], []
                while True:
                    kind, data = await a.receive()
                    if kind == "json" and data.get("type") == "remove":
                        removed.update(tuple(c) for c in data["chunks"])
                    elif kind == "chunk":
                        achunks.append(data)
                    elif kind == "json" and data.get("type") == "status":
                        astat.append(data)
                        if (len(achunks) == 27 and data["pending"] == 0
                                and data["busy"] is False):
                            break
                self.assertEqual(removed, region)
                self.assertEqual({c[0] for c in achunks}, set(chunks_in_view((10, 0, 0), 1.75, 1.75)))
                calls_after_new = len(gen.calls)
                self.assertEqual(calls_after_new, 54)
                ev_seen = await a.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "stats"
                                and it[1]["storage"]["chunks"] == 54),
                    timeout=3,
                )
                ev = ev_seen[-1][1]
                self.assertEqual(ev["memory"]["chunks"], 30)
                self.assertGreaterEqual(ev["memory"]["evictions"], 24)

                # Going back is served from disk; nothing is regenerated.
                await a.send({"type": "camera", "chunk": [0, 0, 0]})
                achunks, astat = [], []
                while True:
                    kind, data = await a.receive()
                    if kind == "chunk":
                        achunks.append(data)
                    elif kind == "json" and data.get("type") == "status":
                        astat.append(data)
                        if (len(achunks) == 27 and data["pending"] == 0
                                and data["busy"] is False):
                            break
                self.assertEqual({c[0] for c in achunks}, region)
                self.assertEqual(len(gen.calls), calls_after_new)

                await a.close()
                await b.close()

    async def test_disk_view_refresh_does_not_block_event_loop(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=1.75, memory_chunks=30)
            gen = FakeGenerator()
            region = chunks_in_view((0, 0, 0), 1.75, 1.75)
            async with run_server(cfg, gen) as (http, ws_url, app):
                service = app[SERVICE_KEY]
                # Pre-populate the canonical store so the view comes from disk.
                for i, c in enumerate(region):
                    service.store.put_tiles(c, bytes([i % 2 + 1]) * 512)
                original = service.store.get_payload_many

                def slow_load(coords):
                    time.sleep(0.4)
                    return original(coords)

                service.store.get_payload_many = slow_load
                user = await connect(ws_url)
                await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                # The slow disk load must not block HTTP/WebSocket handling.
                t0 = time.perf_counter()
                async with aiohttp.ClientSession() as s:
                    async with s.get(http + "/healthz", timeout=0.25) as r:
                        self.assertEqual(r.status, 200)
                        await r.json()
                self.assertLess(time.perf_counter() - t0, 0.25)
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == len(region)
                    and statuses and statuses[-1]["pending"] == 0
                    and statuses[-1]["busy"] is False)
                self.assertEqual({c[0] for c in chunks}, set(region))
                self.assertEqual(gen.calls, [])
                await user.close()

    async def test_round_robin_fairness_and_failure_cooldown(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=1.75, stats_interval=0.05)
            gen = FakeGenerator(delay=0.03, fail={(5, 0, 0)})
            async with run_server(cfg, gen) as (_http, ws_url, _app):
                a = await connect(ws_url)
                await a.wait_for(lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await a.send({"type": "camera", "chunk": [0, 0, 0]})
                b = await connect(ws_url)
                await b.wait_for(lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await b.send({"type": "camera", "chunk": [10, 0, 0]})

                areg = set(chunks_in_view((0, 0, 0), 1.75, 1.75))
                breg = set(chunks_in_view((10, 0, 0), 1.75, 1.75))
                ac, _ = await a.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 27 and statuses
                    and statuses[-1]["pending"] == 0 and statuses[-1]["busy"] is False)
                bc, _ = await b.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 27 and statuses
                    and statuses[-1]["pending"] == 0 and statuses[-1]["busy"] is False)
                self.assertEqual({c[0] for c in ac}, areg)
                self.assertEqual({c[0] for c in bc}, breg)
                # From the moment both users are waiting, jobs alternate between
                # their regions (A may have completed a few jobs before B joined).
                first_b = next(i for i, c in enumerate(gen.calls) if c in breg)
                tail = gen.calls[first_b:first_b + 8]
                self.assertEqual(len(tail), 8)
                for i, c in enumerate(tail):
                    self.assertIn(c, breg if i % 2 == 0 else areg)

                # A failed chunk is reported once, does not spin, and does not
                # keep the loading indicator alive forever.
                c = await connect(ws_url)
                await c.wait_for(lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await c.send({"type": "camera", "chunk": [5, 0, 0]})
                seen = await c.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "status"
                    and it[1]["failed"] >= 1 and it[1]["busy"] is False
                    and it[1]["pending"] == 0)
                errs = [d for k, d in seen if k == "json" and d.get("type") == "chunk_error"]
                self.assertEqual(len(errs), 1)
                self.assertEqual(errs[0]["chunk"], [5, 0, 0])
                st = [d for k, d in seen if k == "json" and d.get("type") == "status"][-1]
                self.assertEqual(st["pending"], 0)
                self.assertEqual(st["pending_chunks"], [])
                await asyncio.sleep(0.1)
                self.assertEqual(gen.calls.count((5, 0, 0)), 1)
                await c.close()
                await a.close()
                await b.close()

    async def test_front_facing_chunks_are_prioritized(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=1, stats_interval=0.05)
            gen = FakeGenerator(delay=0.005)
            async with run_server(cfg, gen) as (_http, ws_url, _app):
                a = await connect(ws_url)
                await a.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await a.send({"type": "camera", "chunk": [0, 0, 0],
                              "eye": [8, 26, 8], "forward": [1, 0, 0]})
                await a.collect_until(
                    lambda chunks, statuses, last: (
                        len(chunks) == len(chunks_in_view((0, 0, 0), 1, 1))
                        and statuses and statuses[-1]["pending"] == 0
                        and statuses[-1]["busy"] is False))
                self.assertEqual(set(gen.calls), set(chunks_in_view((0, 0, 0), 1, 1)))
                # Centre first, then the chunk we look at; chunks behind the
                # camera come after the ones in front.
                self.assertEqual(gen.calls[0], (0, 0, 0))
                self.assertEqual(gen.calls[1], (1, 0, 0))
                self.assertGreater(gen.calls.index((-1, 0, 0)),
                                   gen.calls.index((1, 0, 0)))
                self.assertIn(gen.calls[-1], {(-1, -1, 0), (-1, 1, 0),
                                              (-1, 0, -1), (-1, 0, 1)})
                await a.close()

    async def test_turning_reorders_pending_queue_without_chunk_change(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=1, stats_interval=0.05)
            gen = FakeGenerator(delay=0.2)
            async with run_server(cfg, gen) as (_http, ws_url, _app):
                a = await connect(ws_url)
                await a.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await a.send({"type": "camera", "chunk": [0, 0, 0],
                              "forward": [1, 0, 0]})
                await a.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "status"
                    and it[1].get("current") == [0, 0, 0])
                # Turn around in place: same chunk, new look direction.  The
                # pending list is re-sorted so the new front chunk is first.
                await a.send({"type": "camera", "chunk": [0, 0, 0],
                              "forward": [-1, 0, 0]})
                seen = await a.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "status"
                    and it[1].get("pending_chunks")
                    and it[1]["pending_chunks"][0] == [-1, 0, 0])
                self.assertIn([-1, 0, 0], seen[-1][1]["pending_chunks"])
                await a.close()

    async def test_pending_placeholders_stay_stable_during_disk_lookup(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=1, stats_interval=0.05)
            gen = FakeGenerator(delay=0.2)
            region = set(chunks_in_view((0, 0, 0), 1, 1))
            async with run_server(cfg, gen) as (_http, ws_url, app):
                service = app[SERVICE_KEY]
                original = service.store.get_payload_many
                calls = []
                release = threading.Event()

                def slow_load(coords):
                    calls.append(tuple(coords))
                    release.wait(2.0)
                    return original(coords)

                service.store.get_payload_many = slow_load
                a = await connect(ws_url)
                await a.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                try:
                    await a.send({"type": "camera", "chunk": [0, 0, 0],
                                  "forward": [1, 0, 0]})
                    seen = await a.wait_for(
                        lambda it: it[0] == "json" and it[1].get("type") == "status")
                    st = seen[-1][1]
                    # While the disk lookup is in flight, every missing view
                    # chunk is still a pending placeholder.
                    self.assertEqual(
                        {tuple(c) for c in st["pending_chunks"]}, region)
                    self.assertEqual(st["pending"], len(region))
                    for _ in range(100):
                        if calls:
                            break
                        await asyncio.sleep(0.01)
                    self.assertEqual(len(calls), 1)

                    # Reordering the queue (camera turn) must not empty or
                    # blink the placeholders, and must not re-query disk for
                    # chunks already being looked up.
                    await a.send({"type": "camera", "chunk": [0, 0, 0],
                                  "forward": [-1, 0, 0]})
                    seen = await a.wait_for(
                        lambda it: it[0] == "json" and it[1].get("type") == "status"
                        and it[1].get("pending_chunks")
                        and it[1]["pending_chunks"][0] == [0, 0, 0]
                        and it[1]["pending_chunks"][1] == [-1, 0, 0])
                    st = seen[-1][1]
                    self.assertEqual(
                        {tuple(c) for c in st["pending_chunks"]}, region)
                    self.assertEqual(st["pending"], len(region))
                    self.assertEqual(len(calls), 1)
                    release.set()

                    # Once disk lookup found them absent, another turn while
                    # they are queued still keeps the placeholders and skips
                    # the redundant disk query.
                    seen = await a.wait_for(
                        lambda it: it[0] == "json" and it[1].get("type") == "status"
                        and it[1].get("current") == [0, 0, 0])
                    self.assertEqual(len(calls), 1)
                    await a.send({"type": "camera", "chunk": [0, 0, 0],
                                  "forward": [1, 0, 0]})
                    seen = await a.wait_for(
                        lambda it: it[0] == "json" and it[1].get("type") == "status"
                        and len(it[1].get("pending_chunks") or []) > 1
                        and it[1]["pending_chunks"][1] == [1, 0, 0])
                    st = seen[-1][1]
                    self.assertEqual(
                        {tuple(c) for c in st["pending_chunks"]}, region)
                    self.assertEqual(len(calls), 1)

                    await a.collect_until(
                        lambda chunks, statuses, last: len(chunks) == len(region)
                        and statuses and statuses[-1]["pending"] == 0
                        and statuses[-1]["busy"] is False)
                finally:
                    release.set()
                    await a.close()

    async def test_live_view_radius_and_runtime_limits_without_reset(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=1, stats_interval=0.05)
            gen = FakeGenerator()
            async with run_server(cfg, gen) as (_http, ws_url, app):
                hub = app[HUB_KEY]
                service = app[SERVICE_KEY]
                admin = await connect(ws_url, "admin")
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                user = await connect(ws_url, "secret")
                await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                base = set(chunks_in_view((0, 0, 0), 1, 1))
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == len(base)
                    and statuses and statuses[-1]["pending"] == 0)
                self.assertEqual({c[0] for c in chunks}, base)
                before = {c[0]: c[1] for c in chunks}
                self.assertEqual(len(gen.calls), len(base))

                # Expand the view live: only the new shell is generated and no
                # world reset / welcome / generator reconfiguration happens.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"view_radius": 1.5, "view_height": 2}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                self.assertIn("without resetting", seen[-1][1]["message"])
                self.assertNotIn("welcome",
                                 [d.get("type") for k, d in seen if k == "json"])
                self.assertEqual(hub.config.view_radius, 1.5)
                self.assertEqual(hub.config.view_height, 2.0)
                self.assertEqual(gen.reconfigures, [])
                stored = service.store.stats()["chunks"]
                self.assertGreaterEqual(stored, len(base))
                self.assertLessEqual(stored, len(chunks_in_view((0, 0, 0), 1.5, 2)))
                await admin.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "world_update"
                                and it[1]["world"]["view_radius"] == 1.5
                                and it[1]["world"]["view_height"] == 2))

                expanded = set(chunks_in_view((0, 0, 0), 1.5, 2))
                added = expanded - base
                new_chunks, statuses, removed = [], [], set()
                while True:
                    kind, data = await user.receive()
                    if kind == "json" and data.get("type") == "remove":
                        removed.update(tuple(c) for c in data["chunks"])
                    elif kind == "chunk":
                        new_chunks.append(data)
                    elif kind == "json" and data.get("type") == "status":
                        statuses.append(data)
                        if (len(new_chunks) == len(added) and statuses
                                and statuses[-1]["pending"] == 0
                                and statuses[-1]["busy"] is False):
                            break
                self.assertEqual(removed, set())
                self.assertEqual({c[0] for c in new_chunks}, added)
                self.assertEqual(service.store.stats()["chunks"], len(expanded))
                self.assertEqual(len(gen.calls), len(expanded))
                for coords, payload in before.items():
                    self.assertEqual(service.get_payload(coords), payload)

                # Lower only view_height: the XZ footprint stays, the extra
                # vertical layers leave the client view and nothing is deleted.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"view_height": 1}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                await admin.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "world_update"
                                and it[1]["world"]["view_height"] == 1))
                reduced = set(chunks_in_view((0, 0, 0), 1.5, 1))
                removed, new_chunks, statuses = set(), [], []
                while True:
                    kind, data = await user.receive()
                    if kind == "json" and data.get("type") == "remove":
                        removed.update(tuple(c) for c in data["chunks"])
                    elif kind == "chunk":
                        new_chunks.append(data)
                    elif kind == "json" and data.get("type") == "status":
                        statuses.append(data)
                        if removed and statuses[-1]["pending"] == 0:
                            break
                self.assertEqual(removed, expanded - reduced)
                self.assertEqual(new_chunks, [])
                self.assertEqual(len(gen.calls), len(expanded))
                self.assertEqual(service.store.stats()["chunks"], len(expanded))

                # Shrink both live: chunks leave the client view, nothing is deleted.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"view_radius": 0.5, "view_height": 0.5}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                await admin.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "world_update"
                                and it[1]["world"]["view_radius"] == 0.5
                                and it[1]["world"]["view_height"] == 0.5))
                removed, new_chunks, statuses = set(), [], []
                while True:
                    kind, data = await user.receive()
                    if kind == "json" and data.get("type") == "remove":
                        removed.update(tuple(c) for c in data["chunks"])
                    elif kind == "chunk":
                        new_chunks.append(data)
                    elif kind == "json" and data.get("type") == "status":
                        statuses.append(data)
                        if removed and statuses[-1]["pending"] == 0:
                            break
                self.assertEqual(removed, reduced - {(0, 0, 0)})
                self.assertEqual(new_chunks, [])
                self.assertEqual(len(gen.calls), len(expanded))
                self.assertEqual(service.store.stats()["chunks"], len(expanded))
                user_session = next(s for s in hub.sessions.values() if s.role == "user")
                self.assertEqual(user_session.loaded, {(0, 0, 0)})

                # RAM and LNH limits also apply live.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"memory_chunks": 2, "lnh_chunks": 2}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                self.assertEqual(service.memory_limit, 2)
                self.assertEqual(service.memory_stats()["chunks"], 2)
                self.assertEqual(gen.lnh_limit, 2)
                self.assertEqual(len(gen.lnh), 2)
                self.assertEqual(gen.reconfigures, [])
                self.assertEqual(len(gen.calls), len(expanded))
                self.assertEqual(service.store.stats()["chunks"], len(expanded))

                meta = read_world_meta(cfg.db_path)
                self.assertEqual(meta["settings"]["view_radius"], 0.5)
                self.assertEqual(meta["settings"]["view_height"], 0.5)
                self.assertEqual(meta["settings"]["memory_chunks"], 2)
                self.assertEqual(meta["settings"]["lnh_chunks"], 2)
                await admin.close()
                await user.close()

    async def test_admin_reset_settings_and_shutdown(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0, stats_interval=0.05)
            gen = FakeGenerator()
            shutdown_calls = []
            async with run_server(cfg, gen, shutdown=lambda: shutdown_calls.append(True)) as (
                    _http, ws_url, app):
                user = await connect(ws_url, "secret")
                seen = await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertFalse(seen[-1][1]["admin"])
                self.assertEqual(seen[-1][1]["role"], "user")
                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                first_payload = chunks[0][1]
                self.assertEqual(len(gen.calls), 1)

                # A normal user cannot use admin actions.
                await user.send({"type": "admin", "action": "reset_world"})
                seen = await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertFalse(seen[-1][1]["ok"])
                self.assertIn("admin", seen[-1][1]["error"])
                self.assertEqual(len(gen.calls), 1)

                admin = await connect(ws_url, "admin")
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertTrue(seen[-1][1]["admin"])
                self.assertEqual(seen[-1][1]["role"], "admin")

                # Reset world: store and LNH are cleared, everyone resubscribes.
                await admin.send({"type": "admin", "action": "reset_world"})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                self.assertEqual(seen[-1][1]["action"], "reset_world")
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                seen_u = await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertFalse(seen_u[-1][1]["admin"])
                hub = app[HUB_KEY]
                service = app[SERVICE_KEY]
                self.assertEqual(service.store.stats()["chunks"], 0)
                self.assertEqual(gen.reconfigures[-1]["seed"], cfg.seed)
                self.assertEqual(len(hub.sessions), 2)

                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(len(gen.calls), 2)
                self.assertEqual(chunks[0][1], first_payload)

                # Invalid settings are rejected without touching the world.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"field": "nope"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertFalse(seen[-1][1]["ok"])
                self.assertEqual(service.store.stats()["chunks"], 1)
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"seed": 99, "unknown": 1}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertFalse(seen[-1][1]["ok"])
                self.assertEqual(service.store.stats()["chunks"], 1)

                new_settings = {
                    "preset": "islands", "field": "terrain", "canopy": True,
                    "biomes": True,
                    "mode": "wfc", "seed": 99, "solidity": 0.4, "attempts": 2,
                    "csg_preset": "garden",
                    "view_radius": 0, "view_height": 0,
                    "memory_chunks": 7, "lnh_chunks": 3,
                }
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": new_settings})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                self.assertIn("Settings applied", seen[-1][1]["message"])
                seen_a = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                world = seen_a[-1][1]["world"]
                self.assertEqual(world["preset"], "islands")
                self.assertEqual(world["field"], "terrain")
                self.assertEqual(world["canopy"], True)
                self.assertEqual(world["biomes"], True)
                self.assertEqual(world["mode"], "wfc")
                self.assertEqual(world["seed"], 99)
                self.assertEqual(world["solidity"], 0.4)
                self.assertEqual(world["attempts"], 2)
                self.assertEqual(world["csg_preset"], "garden")
                self.assertEqual(world["memory_chunks"], 7)
                self.assertEqual(world["lnh_chunks"], 3)
                seen_u = await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen_u[-1][1]["world"]["preset"], "islands")
                self.assertEqual(hub.config.seed, 99)
                self.assertEqual(hub.config.memory_chunks, 7)
                self.assertEqual(service.store.stats()["chunks"], 0)
                self.assertEqual(service.memory_limit, 7)
                self.assertEqual(hub.stats_payload()["generation"]["avg_ms"],
                                 {"10": None, "25": None, "100": None})
                rec = gen.reconfigures[-1]
                self.assertEqual(rec["seed"], 99)
                self.assertEqual(rec["field"], "terrain")
                self.assertEqual(rec["canopy"], True)
                self.assertEqual(rec["biomes"], True)
                self.assertEqual(rec["mode"], "wfc")
                self.assertEqual(rec["field_args"], {"solidity": 0.4})
                self.assertEqual(rec["attempts"], 2)
                self.assertEqual(rec["csg_preset"], "garden")
                self.assertEqual(rec["lnh_chunks"], 3)

                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(len(gen.calls), 3)
                self.assertNotEqual(chunks[0][1], first_payload)

                # Admin shutdown notifies everyone and invokes the shutdown hook.
                await admin.send({"type": "admin", "action": "shutdown"})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "server_shutdown")
                await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "server_shutdown")
                await asyncio.sleep(0.5)
                self.assertEqual(shutdown_calls, [True])
                await admin.close()
                await user.close()

    async def test_admin_set_settings_reset_flag(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0, stats_interval=0.05)
            gen = FakeGenerator()
            async with run_server(cfg, gen) as (_http, ws_url, app):
                service = app[SERVICE_KEY]
                admin = await connect(ws_url, "admin")
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await admin.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(len(chunks[0][1]), 4096)
                self.assertEqual(service.store.stats()["chunks"], 1)
                self.assertEqual(gen.reconfigures, [])

                same_settings = {
                    "preset": cfg.preset, "field": cfg.field,
                    "canopy": cfg.canopy, "mode": cfg.mode,
                    "seed": cfg.seed, "solidity": cfg.solidity,
                    "attempts": cfg.attempts, "csg_preset": cfg.csg_preset,
                }
                # Unchanged world-generation settings without the reset flag
                # keep the existing live path (no reset).
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": same_settings})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                self.assertIn("without resetting", seen[-1][1]["message"])
                self.assertNotIn("welcome",
                                 [d.get("type") for k, d in seen if k == "json"])
                self.assertEqual(service.store.stats()["chunks"], 1)
                self.assertEqual(gen.reconfigures, [])

                # A non-boolean reset flag is rejected without touching the world.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": same_settings, "reset": "yes"})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertFalse(seen[-1][1]["ok"])
                self.assertIn("reset", seen[-1][1]["error"])
                self.assertEqual(service.store.stats()["chunks"], 1)
                self.assertEqual(gen.reconfigures, [])

                # With "reset": true the same unchanged settings still reset the
                # world, store, caches and LNH state.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": same_settings, "reset": True})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                self.assertEqual(seen[-1][1]["message"],
                                 "Settings applied; world reset.")
                welcome = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertTrue(welcome[-1][1].get("reset"))
                self.assertEqual(service.store.stats()["chunks"], 0)
                self.assertEqual(service.memory_stats()["chunks"], 0)
                self.assertEqual(len(gen.reconfigures), 1)
                rec = gen.reconfigures[-1]
                self.assertEqual(rec["seed"], cfg.seed)
                self.assertEqual(rec["field"], cfg.field)
                self.assertEqual(rec["mode"], cfg.mode)
                self.assertEqual(rec["csg_preset"], cfg.csg_preset)
                await admin.close()

    async def test_admin_settings_persist_across_restart(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0, stats_interval=0.05)
            new_settings = {
                "format": "chunks",
                "preset": "islands", "field": "terrain", "canopy": True,
                "biomes": True,
                "mode": "wfc", "seed": 99, "solidity": 0.4, "attempts": 2,
                "csg_preset": "garden",
                "view_radius": 0, "view_height": 0,
                "memory_chunks": 7, "lnh_chunks": 3,
            }
            gen1 = FakeGenerator()
            async with run_server(cfg, gen1) as (_http, ws_url, _app):
                admin = await connect(ws_url, "admin")
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": new_settings})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                user = await connect(ws_url, "secret")
                await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                first = chunks[0]
                await user.close()
                await admin.close()

            meta = read_world_meta(cfg.db_path)
            self.assertEqual(meta["settings"], new_settings)
            self.assertEqual(meta["settings"]["biomes"], True)
            self.assertEqual(meta["identity"]["biomes"], True)
            self.assertEqual(gen1.reconfigures[-1]["biomes"], True)
            empty_cli = {k: None for k in new_settings}
            resolved = resolve_world_settings(empty_cli, meta)
            self.assertEqual(resolved, new_settings)
            self.assertTrue(resolved["biomes"])
            resumed = resolve_world_settings(
                {**empty_cli, "biomes": True, "mode": "wfc"}, meta)
            self.assertTrue(resumed["biomes"])
            with self.assertRaises(ValueError):
                resolve_world_settings({**empty_cli, "biomes": False}, meta)

            # Restart with the same command line (no world flags): the stored
            # admin settings are resumed and the stored chunk is served as-is.
            cfg2 = make_config(td, **resolved)
            gen2 = FakeGenerator()
            async with run_server(cfg2, gen2) as (_http, ws_url, _app):
                user = await connect(ws_url, "secret")
                seen = await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                world = seen[-1][1]["world"]
                self.assertEqual(world["preset"], "islands")
                self.assertEqual(world["field"], "terrain")
                self.assertEqual(world["canopy"], True)
                self.assertEqual(world["biomes"], True)
                self.assertEqual(world["mode"], "wfc")
                self.assertEqual(world["seed"], 99)
                self.assertEqual(world["lnh_chunks"], 3)
                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(chunks[0], first)
                self.assertEqual(gen2.calls, [])
                await user.close()

    async def test_lnh_layer_modes_stream_and_switch(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, mode="primitives", view_radius=0,
                              stats_interval=0.05)
            gen = FakeGenerator(mode="primitives")
            async with run_server(cfg, gen) as (http, ws_url, app):
                async with aiohttp.ClientSession() as s:
                    async with s.get(http + "/") as r:
                        text = await r.text()
                        self.assertIn('id="admin-mode"', text)
                        self.assertIn('value="primitives"', text)
                        self.assertIn('value="pruned"', text)
                        self.assertIn("own CSG preset list", text)
                    async with s.get(http + "/static/main.js") as r:
                        js = await r.text()
                        self.assertIn("CSG_PRESET_LABELS", js)
                        for name in ("lattice", "roots", "coral", "ruins"):
                            self.assertIn(name, js)
                    async with s.get(http + "/static/app.js") as r:
                        app_js = await r.text()
                        self.assertIn("csgPresetsForMode", app_js)
                admin = await connect(ws_url, "admin")
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                world = seen[-1][1]["world"]
                self.assertEqual(world["mode"], "primitives")
                self.assertIn("mode", seen[-1][1]["world"])

                await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await admin.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(len(chunks[0][1]), 4096)
                service = app[SERVICE_KEY]
                self.assertEqual(service.store.stats()["chunks"], 1)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)
                self.assertEqual(service.store.get_payload((0, 0, 0)),
                                 chunks[0][1])
                # Cached/disk payload is already final voxels, not re-overlaid.
                self.assertEqual(service.get_payload((0, 0, 0)), chunks[0][1])
                st = service.lnh_stats()
                self.assertEqual(st["mode"], "primitives")
                self.assertEqual(st["layer_records"], 42)
                self.assertEqual(st["csg_cycles"], 1234)

                # Switch to hybrid live through the admin settings path.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"mode": "hybrid"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["mode"], "hybrid")
                rec = gen.reconfigures[-1]
                self.assertEqual(rec["mode"], "hybrid")
                self.assertEqual(service.store.stats()["chunks"], 0)
                self.assertEqual(service.store.stats()["payload_bytes"], 0)
                self.assertEqual(service.lnh_stats()["mode"], "hybrid")

                await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await admin.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(len(chunks[0][1]), 4096)
                self.assertEqual(service.store.get_payload((0, 0, 0)),
                                 chunks[0][1])

                # Switch to pruned (own carved candidate presets + LNH BFS
                # pruning).  Omitting csg_preset picks the pruned default.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"mode": "pruned"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["mode"], "pruned")
                self.assertEqual(seen[-1][1]["world"]["csg_preset"], "lattice")
                self.assertEqual(gen.reconfigures[-1]["mode"], "pruned")
                self.assertEqual(gen.reconfigures[-1]["csg_preset"], "lattice")
                self.assertEqual(service.store.stats()["chunks"], 0)
                self.assertEqual(service.lnh_stats()["mode"], "pruned")
                await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await admin.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(len(chunks[0][1]), 4096)
                st = service.lnh_stats()
                self.assertEqual(st["prune_cycles"], 99)
                self.assertEqual(st["pruned"], 7)

                # A primitives preset name is rejected in pruned mode without
                # touching the current world.
                before_reconfig = len(gen.reconfigures)
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"mode": "pruned",
                                               "csg_preset": "spires"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertFalse(seen[-1][1]["ok"])
                self.assertIn("csg_preset", seen[-1][1]["error"])
                self.assertEqual(len(gen.reconfigures), before_reconfig)
                self.assertEqual(service.store.stats()["chunks"], 1)

                # Changing the pruned CSG preset resets the layer-mode world.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"mode": "pruned",
                                               "csg_preset": "roots"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["csg_preset"], "roots")
                self.assertEqual(gen.reconfigures[-1]["csg_preset"], "roots")
                self.assertEqual(service.store.stats()["chunks"], 0)

                # The seed is part of layer-mode identity too (all CSG
                # presets are seeded), so changing it resets the layer world
                # and reaches the generator.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"mode": "pruned",
                                               "csg_preset": "lattice",
                                               "seed": 123}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["seed"], 123)
                self.assertEqual(seen[-1][1]["world"]["csg_preset"], "lattice")
                self.assertEqual(gen.reconfigures[-1]["seed"], 123)
                self.assertEqual(service.store.stats()["chunks"], 0)
                await admin.close()

    async def test_format_admin_html_and_morton_switch(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0, stats_interval=0.05)
            gen = FakeGenerator()
            async with run_server(cfg, gen) as (http, ws_url, app):
                async with aiohttp.ClientSession() as s:
                    async with s.get(http + "/") as r:
                        html = await r.text()
                    self.assertIn('id="admin-format"', html)
                    self.assertIn('value="chunks"', html)
                    self.assertIn('value="morton"', html)
                    self.assertIn('id="admin-biomes"', html)
                    self.assertIn('data-biomes-only', html)
                    self.assertIn('value="mixed"', html)
                    self.assertLess(html.index('id="admin-format"'),
                                    html.index('id="admin-preset"'))
                    self.assertIn("chunks — per-chunk WFC/LNH layers", html)
                    self.assertIn("morton — global Morton-key LNH world", html)
                    async with s.get(http + "/static/main.js") as r:
                        js = await r.text()
                    for token in ("admin-format", "hills", "caverns",
                                  "csgPresetsForMode", "admin-biomes",
                                  "data-biomes-only"):
                        self.assertIn(token, js)
                    async with s.get(http + "/static/app.js") as r:
                        app_js = await r.text()
                    for token in ("FORMATS", "modesForFormat", "genSettingsFor",
                                  "modeUsesBiomes"):
                        self.assertIn(token, app_js)
                admin = await connect(ws_url, "admin")
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["format"], "chunks")
                service = app[SERVICE_KEY]

                async def get_chunk():
                    await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                    chunks, _ = await admin.collect_until(
                        lambda chunks, statuses, last: len(chunks) == 1
                        and statuses and statuses[-1]["pending"] == 0)
                    return chunks[0][1]

                payload = await get_chunk()
                self.assertEqual(len(payload), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 512)
                self.assertEqual(len(service.store.get_payload((0, 0, 0))), 512)

                # Switch chunks -> morton: identity changes -> world reset.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"format": "morton"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                self.assertIn("world reset", seen[-1][1]["message"])
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                world = seen[-1][1]["world"]
                self.assertEqual(world["format"], "morton")
                self.assertEqual(world["mode"], "fields")
                self.assertEqual(world["csg_preset"], "hills")
                rec = gen.reconfigures[-1]
                self.assertEqual((rec["format"], rec["mode"], rec["csg_preset"]),
                                 ("morton", "fields", "hills"))
                self.assertEqual(service.store.stats()["chunks"], 0)
                st = service.lnh_stats()
                self.assertEqual(st["mode"], "morton")
                self.assertEqual(st["format"], "morton")
                self.assertEqual(st["csg_preset"], "hills")
                self.assertEqual(st["csg_steps"], 3)

                morton_payload = await get_chunk()
                self.assertEqual(len(morton_payload), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)
                self.assertEqual(service.store.get_payload((0, 0, 0)),
                                 morton_payload)
                self.assertEqual(service.get_payload((0, 0, 0)), morton_payload)
                st = service.lnh_stats()
                self.assertEqual(st["layer_records"], 42)
                self.assertEqual(st["emit_records"], 64)
                self.assertEqual(st["csg_cycles"], 1234)

                # morton csg mode with its own preset list.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"format": "morton",
                                               "mode": "csg",
                                               "csg_preset": "spires"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["mode"], "csg")
                self.assertEqual(seen[-1][1]["world"]["csg_preset"], "spires")
                self.assertEqual(gen.reconfigures[-1]["mode"], "csg")
                self.assertEqual(gen.reconfigures[-1]["csg_preset"], "spires")
                csg_payload = await get_chunk()
                self.assertEqual(len(csg_payload), 4096)
                self.assertNotEqual(csg_payload, morton_payload)

                # A chunks preset is rejected in morton without touching the world.
                before = len(gen.reconfigures)
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"format": "morton",
                                               "csg_preset": "crystals"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertFalse(seen[-1][1]["ok"])
                self.assertIn("csg_preset", seen[-1][1]["error"])
                self.assertEqual(len(gen.reconfigures), before)
                self.assertEqual(service.store.stats()["chunks"], 1)

                # Switch morton -> chunks: auto-defaults mode primitives /
                # spires and resets; chunks still stream 4096-byte voxel
                # payloads.
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"format": "chunks"}})
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                self.assertTrue(seen[-1][1]["ok"])
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                world = seen[-1][1]["world"]
                self.assertEqual(world["format"], "chunks")
                self.assertEqual(world["mode"], "primitives")
                self.assertEqual(world["csg_preset"], "spires")
                self.assertEqual(gen.reconfigures[-1]["format"], "chunks")
                self.assertEqual(service.store.stats()["chunks"], 0)
                chunks_payload = await get_chunk()
                self.assertEqual(len(chunks_payload), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)
                st = service.lnh_stats()
                self.assertEqual(st["mode"], "primitives")
                self.assertNotEqual(st.get("format"), "morton")
                await admin.close()

    async def test_graph_native_morton_mode_switch_and_presets(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0, stats_interval=0.05)
            gen = FakeGenerator()
            async with run_server(cfg, gen) as (http, ws_url, app):
                async with aiohttp.ClientSession() as s:
                    async with s.get(http + "/") as r:
                        html = await r.text()
                    for token in ("graph (chambers/bridges)",
                                  "percolation (caverns/channels)",
                                  "regions (hills/caverns)"):
                        self.assertIn(token, html)
                    async with s.get(http + "/static/main.js") as r:
                        js = await r.text()
                    for token in ("graph — persistent feature-graph terrain",
                                  "percolation — connected-component caves",
                                  "regions — region-graph macro terrain",
                                  "chambers — graph chambers and halls",
                                  "channels — connected percolation channels",
                                  "hills — region-graph rolling hills"):
                        self.assertIn(token, js)
                    async with s.get(http + "/static/app.js") as r:
                        app_js = await r.text()
                    for token in ("'graph'", "'percolation'", "'regions'",
                                  "'chambers'", "'bridges'", "'channels'"):
                        self.assertIn(token, app_js)
                service = app[SERVICE_KEY]
                admin = await connect(ws_url, "admin")
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["mode"], "wfc")

                async def get_chunk():
                    await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                    chunks, _ = await admin.collect_until(
                        lambda chunks, statuses, last: len(chunks) == 1
                        and statuses and statuses[-1]["pending"] == 0)
                    return chunks[0][1]

                async def set_settings(settings):
                    await admin.send({"type": "admin", "action": "set_settings",
                                      "settings": settings})
                    res = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "admin_result")
                    self.assertTrue(res[-1][1]["ok"], res[-1][1])
                    welcome = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "welcome")
                    return welcome[-1][1]["world"]

                modes = {
                    "graph": ("chambers", "bridges"),
                    "percolation": ("caverns", "channels"),
                    "regions": ("hills", "caverns"),
                }
                payloads = {}
                for mode, presets in modes.items():
                    world = await set_settings({
                        "format": "morton", "mode": mode})
                    self.assertEqual((world["format"], world["mode"],
                                      world["csg_preset"]),
                                     ("morton", mode, presets[0]))
                    self.assertFalse(world["biomes"])
                    rec = gen.reconfigures[-1]
                    self.assertEqual((rec["format"], rec["mode"],
                                      rec["csg_preset"]),
                                     ("morton", mode, presets[0]))
                    self.assertEqual(service.store.stats()["chunks"], 0)
                    st = service.lnh_stats()
                    self.assertEqual((st["format"], st["mode"],
                                      st["csg_preset"]),
                                     ("morton", mode, presets[0]))
                    payload = await get_chunk()
                    self.assertEqual(len(payload), 4096)
                    self.assertEqual(service.store.get_payload((0, 0, 0)),
                                     payload)
                    st = service.lnh_stats()
                    self.assertEqual(st["layer_records"], 42)
                    self.assertEqual(st["emit_records"], 64)
                    self.assertEqual(st["csg_cycles"], 1234)
                    payloads[(mode, presets[0])] = payload

                    # Switching the mode-specific preset resets the world and
                    # changes the generated payload.
                    world = await set_settings({"csg_preset": presets[1]})
                    self.assertEqual(world["csg_preset"], presets[1])
                    self.assertEqual(gen.reconfigures[-1]["csg_preset"],
                                     presets[1])
                    self.assertEqual(service.store.stats()["chunks"], 0)
                    payload2 = await get_chunk()
                    self.assertEqual(len(payload2), 4096)
                    self.assertNotEqual(payload2, payload)
                    payloads[(mode, presets[1])] = payload2

                    # A preset from another mode is rejected without touching
                    # the current world.
                    before = len(gen.reconfigures)
                    await admin.send({
                        "type": "admin", "action": "set_settings",
                        "settings": {"mode": mode, "csg_preset": "garden"},
                    })
                    res = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "admin_result")
                    self.assertFalse(res[-1][1]["ok"])
                    self.assertIn("csg_preset", res[-1][1]["error"])
                    self.assertEqual(len(gen.reconfigures), before)

                # Every mode/preset combination yields a distinct payload.
                self.assertEqual(len(set(payloads.values())), len(payloads))
                # Invalid mode is rejected without touching the world.
                before = len(gen.reconfigures)
                await admin.send({
                    "type": "admin", "action": "set_settings",
                    "settings": {"format": "morton", "mode": "bogus"},
                })
                res = await admin.wait_for(
                    lambda it: it[0] == "json"
                    and it[1].get("type") == "admin_result")
                self.assertFalse(res[-1][1]["ok"])
                self.assertIn("mode", res[-1][1]["error"])
                self.assertEqual(len(gen.reconfigures), before)
                await admin.close()

    async def test_morton_hierarchical_mode_switch_and_preset(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0, stats_interval=0.05)
            gen = FakeGenerator()
            async with run_server(cfg, gen) as (http, ws_url, app):
                async with aiohttp.ClientSession() as s:
                    async with s.get(http + "/") as r:
                        html = await r.text()
                    self.assertIn("4³ macro + 2³ fine WFC", html)
                    self.assertIn("Morton-keyed LNH", html)
                    async with s.get(http + "/static/main.js") as r:
                        js = await r.text()
                    self.assertIn("hierarchical — 4³ macro + 2³ fine WFC", js)
                    self.assertIn("Morton-keyed LNH", js)
                service = app[SERVICE_KEY]
                admin = await connect(ws_url, "admin")
                seen = await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["mode"], "wfc")

                async def get_chunk():
                    await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                    chunks, _ = await admin.collect_until(
                        lambda chunks, statuses, last: len(chunks) == 1
                        and statuses and statuses[-1]["pending"] == 0)
                    return chunks[0][1]

                async def set_settings(settings):
                    await admin.send({"type": "admin", "action": "set_settings",
                                      "settings": settings})
                    res = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "admin_result")
                    self.assertTrue(res[-1][1]["ok"], res[-1][1])
                    welcome = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "welcome")
                    return welcome[-1][1]["world"]

                self.assertEqual(len(await get_chunk()), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 512)

                # Switch to morton + hierarchical: reset, pass the preset to
                # the generator, keep field/attempts and drop csg_preset.
                world = await set_settings({
                    "format": "morton", "mode": "hierarchical"})
                self.assertEqual(world["format"], "morton")
                self.assertEqual(world["mode"], "hierarchical")
                self.assertEqual(world["field"], cfg.field)
                self.assertEqual(world["attempts"], cfg.attempts)
                rec = gen.reconfigures[-1]
                self.assertEqual((rec["format"], rec["mode"], rec["preset"]),
                                 ("morton", "hierarchical", cfg.preset))
                self.assertEqual(service.store.stats()["chunks"], 0)
                st = service.lnh_stats()
                self.assertEqual((st["mode"], st["format"]),
                                 ("hierarchical", "morton"))

                payload = await get_chunk()
                self.assertEqual(len(payload), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)
                self.assertEqual(service.store.get_payload((0, 0, 0)), payload)
                st = service.lnh_stats()
                self.assertEqual(st["mode"], "hierarchical")
                self.assertEqual(st["format"], "morton")
                self.assertEqual(st["chunks"], 1)
                self.assertEqual(st["cells"], 512 + 64)

                # Switch to morton fields: back to the kernel Morton generator.
                world = await set_settings({"mode": "fields"})
                self.assertEqual((world["format"], world["mode"],
                                  world["csg_preset"]),
                                 ("morton", "fields", "hills"))
                rec = gen.reconfigures[-1]
                self.assertEqual((rec["format"], rec["mode"], rec["csg_preset"]),
                                 ("morton", "fields", "hills"))
                st = service.lnh_stats()
                self.assertEqual((st["mode"], st["format"]),
                                 ("morton", "morton"))
                self.assertEqual(len(await get_chunk()), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)
                st = service.lnh_stats()
                self.assertEqual(st["layer_records"], 42)

                # Back to morton hierarchical, then chunks primitives.
                world = await set_settings({"mode": "hierarchical"})
                self.assertEqual((world["format"], world["mode"]),
                                 ("morton", "hierarchical"))
                self.assertEqual(service.lnh_stats()["mode"], "hierarchical")
                world = await set_settings({"format": "chunks"})
                self.assertEqual((world["format"], world["mode"],
                                  world["csg_preset"]),
                                 ("chunks", "primitives", "spires"))
                self.assertEqual(service.lnh_stats()["mode"], "primitives")
                self.assertEqual(len(await get_chunk()), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)
                await admin.close()

    async def test_wfc_tileset_admin_switch_and_gallery(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0, stats_interval=0.05)
            gen = FakeGenerator()
            async with run_server(cfg, gen) as (http, ws_url, app):
                async with aiohttp.ClientSession() as s:
                    async with s.get(http + "/") as r:
                        html = await r.text()
                    self.assertIn('value="wfc-tileset"', html)
                    self.assertIn(
                        "wfc-tileset — floating WFC tileset gallery", html)
                    self.assertIn('data-tileset-hide', html)
                    self.assertIn('id="admin-seed" type="number"', html)
                    async with s.get(http + "/static/main.js") as r:
                        js = await r.text()
                    for token in ("fine — 2³ tile board",
                                  "macro — 4³ macro tile board",
                                  "wfc-tileset", "data-tileset-hide",
                                  "gallery_mode"):
                        self.assertIn(token, js)
                service = app[SERVICE_KEY]
                admin = await connect(ws_url, "admin")
                seen = await admin.wait_for(
                    lambda it: it[0] == "json"
                    and it[1].get("type") == "welcome")
                self.assertEqual(seen[-1][1]["world"]["format"], "chunks")

                async def get_chunk():
                    await admin.send({"type": "camera", "chunk": [0, 0, 0]})
                    chunks, _ = await admin.collect_until(
                        lambda chunks, statuses, last: len(chunks) == 1
                        and statuses and statuses[-1]["pending"] == 0)
                    return chunks[0][1]

                async def set_settings(settings):
                    await admin.send({"type": "admin", "action": "set_settings",
                                      "settings": settings})
                    res = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "admin_result")
                    self.assertTrue(res[-1][1]["ok"], res[-1][1])
                    welcome = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "welcome")
                    return welcome[-1][1]["world"]

                self.assertEqual(len(await get_chunk()), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 512)

                # chunks -> morton -> wfc-tileset -> chunks.
                world = await set_settings({"format": "morton"})
                self.assertEqual((world["format"], world["mode"],
                                  world["csg_preset"]),
                                 ("morton", "fields", "hills"))
                self.assertEqual(len(await get_chunk()), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)

                world = await set_settings({"format": "wfc-tileset"})
                self.assertEqual((world["format"], world["mode"],
                                  world["preset"], world["csg_preset"]),
                                 ("wfc-tileset", "fine", "caves", "garden"))
                rec = gen.reconfigures[-1]
                self.assertEqual((rec["format"], rec["mode"], rec["preset"]),
                                 ("wfc-tileset", "fine", "caves"))
                self.assertEqual(service.store.stats()["chunks"], 0)
                st = service.lnh_stats()
                self.assertEqual(st["mode"], "wfc-tileset")
                self.assertEqual(st["format"], "wfc-tileset")
                self.assertEqual(st["gallery_mode"], "fine")
                self.assertEqual(st["tiles"], 3)
                self.assertEqual(st["chunks"], 0)
                fine_payload = await get_chunk()
                self.assertEqual(len(fine_payload), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)

                # Switch gallery mode and preset.
                world = await set_settings({
                    "mode": "macro", "preset": "grove"})
                self.assertEqual((world["format"], world["mode"],
                                  world["preset"]),
                                 ("wfc-tileset", "macro", "grove"))
                rec = gen.reconfigures[-1]
                self.assertEqual((rec["format"], rec["mode"], rec["preset"]),
                                 ("wfc-tileset", "macro", "grove"))
                self.assertEqual(service.lnh_stats()["gallery_mode"], "macro")
                macro_payload = await get_chunk()
                self.assertEqual(len(macro_payload), 4096)
                self.assertNotEqual(macro_payload, fine_payload)

                # Invalid gallery modes are rejected without touching the world.
                before = len(gen.reconfigures)
                await admin.send({"type": "admin", "action": "set_settings",
                                  "settings": {"format": "wfc-tileset",
                                               "mode": "wfc"}})
                res = await admin.wait_for(
                    lambda it: it[0] == "json"
                    and it[1].get("type") == "admin_result")
                self.assertFalse(res[-1][1]["ok"])
                self.assertIn("mode", res[-1][1]["error"])
                self.assertEqual(len(gen.reconfigures), before)
                self.assertEqual(service.store.stats()["chunks"], 1)

                world = await set_settings({"format": "chunks"})
                self.assertEqual((world["format"], world["mode"],
                                  world["csg_preset"]),
                                 ("chunks", "primitives", "spires"))
                self.assertEqual(gen.reconfigures[-1]["format"], "chunks")
                self.assertEqual(service.lnh_stats()["mode"], "primitives")
                self.assertEqual(len(await get_chunk()), 4096)
                self.assertEqual(service.store.stats()["payload_bytes"], 4096)
                await admin.close()

    async def test_admin_switch_swaps_generator_across_gallery_boundary(self):
        from tests.fakes import FakeTileset
        from world_server.tileset_gallery import TilesetGalleryGenerator

        class GpcLike(FakeGenerator):
            FORMATS = ("chunks", "morton")

            def __init__(self):
                super().__init__()
                self.closed = False

            def reconfigure(self, tileset, *, seed, field, field_args,
                            attempts, lnh_chunks, mode="wfc", csg_preset=None,
                            format="chunks", preset=None, canopy=False,
                            biomes=False):
                if format == "wfc-tileset":
                    raise ValueError(
                        "wfc-tileset is served by TilesetGalleryGenerator, "
                        "not GpcGenerator")
                super().reconfigure(
                    tileset, seed=seed, field=field, field_args=field_args,
                    attempts=attempts, lnh_chunks=lnh_chunks, mode=mode,
                    csg_preset=csg_preset, format=format, preset=preset,
                    canopy=canopy, biomes=biomes)

            def close(self):
                self.closed = True

        created = []

        def factory(config, tileset):
            if config.format == "wfc-tileset":
                return TilesetGalleryGenerator(
                    tileset, seed=config.seed, field=config.field,
                    field_args=config.field_args, attempts=config.attempts,
                    lnh_chunks=config.lnh_chunks, mode=config.mode,
                    csg_preset=config.csg_preset, format=config.format,
                    preset=config.preset)
            gen = GpcLike()
            gen.reconfigure(
                tileset, seed=config.seed, field=config.field,
                field_args=config.field_args, attempts=config.attempts,
                lnh_chunks=config.lnh_chunks, mode=config.mode,
                csg_preset=config.csg_preset, format=config.format,
                preset=config.preset, canopy=config.canopy,
                biomes=config.biomes)
            created.append(gen)
            return gen

        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, ephemeral=True, view_radius=0)
            gen = GpcLike()
            async with run_server(
                    cfg, gen, tileset_factory=lambda name: FakeTileset(),
                    generator_factory=factory) as (_http, ws_url, app):
                service = app[SERVICE_KEY]
                admin = await connect(ws_url, "admin")
                await admin.wait_for(
                    lambda it: it[0] == "json"
                    and it[1].get("type") == "welcome")

                async def set_settings(settings):
                    await admin.send({"type": "admin",
                                      "action": "set_settings",
                                      "settings": settings})
                    res = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "admin_result")
                    self.assertTrue(res[-1][1]["ok"], res[-1][1])
                    welcome = await admin.wait_for(
                        lambda it: it[0] == "json"
                        and it[1].get("type") == "welcome")
                    return welcome[-1][1]["world"]

                world = await set_settings({"format": "wfc-tileset"})
                self.assertEqual((world["format"], world["mode"]),
                                 ("wfc-tileset", "fine"))
                self.assertIsInstance(service.generator,
                                      TilesetGalleryGenerator)
                self.assertTrue(gen.closed)
                payload, meta = service.generator.generate((0, 0, 0))
                self.assertEqual(len(payload), 4096)
                self.assertEqual(meta["format"], "wfc-tileset")

                # Preset/mode switches within the gallery reconfigure in place
                # (and accept the shared canopy/biomes keyword arguments).
                world = await set_settings({"preset": "grove"})
                self.assertEqual((world["format"], world["preset"]),
                                 ("wfc-tileset", "grove"))
                self.assertIsInstance(service.generator,
                                      TilesetGalleryGenerator)
                world = await set_settings(
                    {"mode": "macro", "preset": "caves"})
                self.assertEqual((world["format"], world["mode"],
                                  world["preset"]),
                                 ("wfc-tileset", "macro", "caves"))
                self.assertEqual(
                    service.lnh_stats()["gallery_mode"], "macro")

                world = await set_settings({"format": "chunks"})
                self.assertEqual((world["format"], world["mode"]),
                                 ("chunks", "primitives"))
                self.assertIsInstance(service.generator, GpcLike)
                self.assertIsNot(service.generator, gen)
                self.assertEqual(len(created), 1)
                self.assertEqual(service.lnh_stats()["mode"], "primitives")
                self.assertEqual(
                    len(service.generate_blocking((0, 0, 0))), 4096)
                await admin.close()

    async def test_create_app_wfc_tileset_uses_gallery_without_gpc(self):
        from tests.fakes import FakeTileset
        from world_server.app import create_app
        from world_server.tileset_gallery import TilesetGalleryGenerator

        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, format="wfc-tileset", mode="fine",
                              preset="caves", ephemeral=True)
            app = create_app(
                cfg, tileset_factory=lambda name: FakeTileset())
            service = app[SERVICE_KEY]
            hub = app[HUB_KEY]
            try:
                self.assertIsInstance(service.generator,
                                      TilesetGalleryGenerator)
                payload, meta = service.generator.generate((0, 0, 0))
                self.assertEqual(len(payload), 4096)
                self.assertEqual(meta["format"], "wfc-tileset")
                self.assertEqual(meta["mode"], "fine")
                self.assertEqual(meta["tiles"], 3)
                stored = service.generate_blocking((0, 0, 0))
                self.assertEqual(len(stored), 4096)
                self.assertEqual(service.lnh_stats()["mode"], "wfc-tileset")
                self.assertEqual(
                    service.lnh_stats()["gallery_mode"], "fine")
                self.assertEqual(
                    cfg.world_identity()["format"], "wfc-tileset")
            finally:
                await hub.close()
                service.close()

    def test_cli_accepts_wfc_tileset_format_and_modes(self):
        from server import parse_args

        args = parse_args(["--format", "wfc-tileset", "--mode", "macro",
                           "--preset", "caves"])
        self.assertEqual((args.format, args.mode, args.preset),
                         ("wfc-tileset", "macro", "caves"))
        args = parse_args(["--format", "wfc-tileset", "--mode", "fine"])
        self.assertEqual((args.format, args.mode), ("wfc-tileset", "fine"))
        defaults = parse_args([])
        self.assertTrue(defaults.ephemeral)
        self.assertFalse(parse_args(["--no-ephemeral"]).ephemeral)
        self.assertIsNone(defaults.biomes)
        self.assertTrue(parse_args(["--biomes"]).biomes)
        self.assertFalse(parse_args(["--no-biomes"]).biomes)
        empty_cli = {k: None for k in
                     ("format", "preset", "field", "canopy", "biomes", "mode",
                      "seed", "solidity", "attempts", "csg_preset",
                      "view_radius", "view_height", "memory_chunks",
                      "lnh_chunks")}
        with self.assertRaises(ValueError):
            resolve_world_settings(
                {**empty_cli, "format": "wfc-tileset", "mode": "wfc"}, None)
        with self.assertRaises(ValueError):
            resolve_world_settings(
                {**empty_cli, "format": "wfc-tileset", "mode": "fields"}, None)

    async def test_ephemeral_mode_never_touches_disk(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "nested" / "world.sqlite3"
            cfg = make_config(td, ephemeral=True, db_path=db_path, view_radius=0)
            gen1 = FakeGenerator()
            async with run_server(cfg, gen1) as (_http, ws_url, app):
                self.assertFalse(db_path.exists())
                self.assertFalse(db_path.parent.exists())
                user = await connect(ws_url, "secret")
                seen = await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                self.assertTrue(seen[-1][1]["world"]["ephemeral"])
                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                chunks, _ = await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(len(chunks[0][1]), 4096)
                seen = await user.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "stats"
                                and it[1]["storage"]["mode"] == "memory"
                                and it[1]["storage"]["chunks"] == 1),
                    timeout=3)
                st = seen[-1][1]
                self.assertEqual(st["storage"]["bytes"], 512)
                self.assertNotIn("disk", st)
                self.assertFalse(db_path.exists())
                self.assertFalse(db_path.parent.exists())
                # Admin reset clears the in-memory canonical store.
                admin = await connect(ws_url, "admin")
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await admin.send({"type": "admin", "action": "reset_world"})
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "admin_result")
                await admin.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                seen = await admin.wait_for(
                    lambda it: (it[0] == "json" and it[1].get("type") == "stats"
                                and it[1]["storage"]["chunks"] == 0),
                    timeout=3)
                self.assertEqual(seen[-1][1]["storage"]["mode"], "memory")
                await admin.close()
                await user.close()
                self.assertFalse(db_path.exists())

            # Restart starts empty: nothing was persisted.
            gen2 = FakeGenerator()
            async with run_server(cfg, gen2) as (_http, ws_url, _app):
                user = await connect(ws_url, "secret")
                await user.wait_for(
                    lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await user.send({"type": "camera", "chunk": [0, 0, 0]})
                await user.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(gen2.calls, [(0, 0, 0)])
                self.assertFalse(db_path.exists())
                self.assertFalse(db_path.parent.exists())
                await user.close()

    async def test_generation_time_averages(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td)
            async with run_server(cfg, FakeGenerator()) as (_http, _ws_url, app):
                hub = app[HUB_KEY]
                self.assertEqual(hub.stats_payload()["generation"]["avg_ms"],
                                 {"10": None, "25": None, "100": None})
                for i in range(1, 101):
                    hub.gen_times_ms.append(float(i))
                avg = hub.stats_payload()["generation"]["avg_ms"]
                self.assertAlmostEqual(avg["10"], 95.5)
                self.assertAlmostEqual(avg["25"], 88.0)
                self.assertAlmostEqual(avg["100"], 50.5)
                # Fewer than N samples average what is available so far.
                hub.gen_times_ms.clear()
                for i in range(1, 6):
                    hub.gen_times_ms.append(float(i))
                avg = hub.stats_payload()["generation"]["avg_ms"]
                self.assertAlmostEqual(avg["10"], 3.0)
                self.assertAlmostEqual(avg["25"], 3.0)
                self.assertAlmostEqual(avg["100"], 3.0)

    async def test_persistence_across_restart(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_config(td, view_radius=0)
            gen1 = FakeGenerator()
            async with run_server(cfg, gen1) as (_http, ws_url, _app):
                a = await connect(ws_url)
                await a.wait_for(lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await a.send({"type": "camera", "chunk": [2, 0, 0]})
                chunks, _ = await a.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                first = chunks[0]
                self.assertEqual(gen1.calls, [(2, 0, 0)])
                await a.close()

            gen2 = FakeGenerator()
            async with run_server(cfg, gen2) as (_http, ws_url, _app):
                a = await connect(ws_url)
                await a.wait_for(lambda it: it[0] == "json" and it[1].get("type") == "welcome")
                await a.send({"type": "camera", "chunk": [2, 0, 0]})
                chunks, _ = await a.collect_until(
                    lambda chunks, statuses, last: len(chunks) == 1 and statuses
                    and statuses[-1]["pending"] == 0)
                self.assertEqual(chunks[0], first)
                self.assertEqual(gen2.calls, [])
                await a.close()


if __name__ == "__main__":
    unittest.main()
