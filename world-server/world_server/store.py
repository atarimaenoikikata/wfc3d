"""Canonical, disk-backed chunk store (SQLite).

Chunks are immutable once generated: the first result for a coordinate is kept
forever, so eviction from the RAM cache or the kernel's LNH and server restarts
never change a chunk that a client has already seen.

Only the 512 tile ids are stored (voxels are derived on read), which keeps the
database small.  The store is shared between the event-loop thread (reads) and
the single GPC worker thread (writes); a lock serialises access to the SQLite
connection, and WAL keeps commits cheap.

The database also records the world identity and the admin-configurable world
settings, so restarting without world flags resumes the configured world.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from wfc3d.layers import default_csg_preset

from .config import (
    WORLD_DEFAULTS, WORLD_KEYS, WORLD_FORMATS, default_mode_for,
    modes_for_format,
)

SCHEMA_VERSION = 1
TILE_COUNT = 512
VOXEL_COUNT = 4096
PAYLOAD_SIZES = (TILE_COUNT, VOXEL_COUNT)


def _payload_size_for(world_identity: dict | None) -> int:
    ident = world_identity or {}
    fmt = ident.get("format", "chunks")
    mode = ident.get("mode", "wfc")
    if fmt in ("morton", "wfc-tileset"):
        return VOXEL_COUNT
    return TILE_COUNT if mode == "wfc" else VOXEL_COUNT


class StoreError(RuntimeError):
    pass


def _dumps(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def read_world_meta(path: str | os.PathLike) -> dict | None:
    """Read the stored identity/settings without creating or modifying the DB.

    Returns ``None`` when the file does not exist or has no world metadata.
    """
    p = Path(path)
    if not p.exists():
        return None
    try:
        conn = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return None
    try:
        rows = {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM meta")}
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    if "world" not in rows:
        return None
    try:
        identity = json.loads(rows["world"])
    except (TypeError, ValueError):
        return None
    if not isinstance(identity, dict):
        return None
    fmt = identity.get("format", WORLD_DEFAULTS["format"])
    # Legacy chunks identities omitted ``mode`` and were always WFC.
    mode = identity.get("mode", "wfc")
    if fmt in WORLD_FORMATS and mode not in modes_for_format(fmt):
        mode = default_mode_for(fmt)
    derived = {
        "format": fmt,
        "preset": identity.get("preset", WORLD_DEFAULTS["preset"]),
        "field": identity.get("field", WORLD_DEFAULTS["field"]),
        "canopy": bool(identity.get(
            "canopy", identity.get("field") == "canopy")),
        "biomes": bool(identity.get("biomes", False)),
        "mode": mode,
        "seed": identity.get("seed", WORLD_DEFAULTS["seed"]),
        "solidity": identity.get("field_args", {}).get(
            "solidity", WORLD_DEFAULTS["solidity"]),
        "attempts": identity.get("attempts", WORLD_DEFAULTS["attempts"]),
        "csg_preset": identity.get("csg_preset", default_csg_preset(mode)),
        "view_radius": WORLD_DEFAULTS["view_radius"],
        "view_height": WORLD_DEFAULTS["view_height"],
        "memory_chunks": WORLD_DEFAULTS["memory_chunks"],
        "lnh_chunks": WORLD_DEFAULTS["lnh_chunks"],
    }
    if fmt == "wfc-tileset":
        derived["csg_preset"] = "garden"
    settings = dict(derived)
    if "settings" in rows:
        try:
            stored = json.loads(rows["settings"])
        except (TypeError, ValueError):
            stored = None
        if isinstance(stored, dict):
            settings.update({k: stored[k] for k in WORLD_KEYS if k in stored})
    return {"identity": identity, "settings": settings}


class MemoryStore:
    """Ephemeral canonical store: chunks live only in this process's RAM.

    It implements the same small interface as :class:`ChunkStore`, so the
    service, scheduler and admin reset code do not need a separate path.  No
    SQLite connection and no files are created.
    """

    mode = "memory"

    def __init__(self):
        self._lock = threading.RLock()
        self._chunks: dict[tuple[int, int, int], bytes] = {}

    def get_payload(self, coords) -> bytes | None:
        with self._lock:
            return self._chunks.get(tuple(int(c) for c in coords))

    def get_tiles(self, coords) -> bytes | None:
        return self.get_payload(coords)

    def get_payload_many(self, coords) -> dict[tuple[int, int, int], bytes]:
        with self._lock:
            out = {}
            for coord in dict.fromkeys(tuple(int(v) for v in c) for c in coords):
                data = self._chunks.get(coord)
                if data is not None:
                    out[coord] = data
            return out

    def get_tiles_many(self, coords) -> dict[tuple[int, int, int], bytes]:
        return self.get_payload_many(coords)

    def has_tiles(self, coords) -> bool:
        with self._lock:
            return tuple(int(c) for c in coords) in self._chunks

    def put_payload(self, coords, payload: bytes, *, tolerance: int = 0,
                    attempts: int = 1) -> bytes:
        key = tuple(int(c) for c in coords)
        data = bytes(payload)
        if len(data) not in PAYLOAD_SIZES:
            raise ValueError(
                f"payload must be {TILE_COUNT} tiles or {VOXEL_COUNT} voxels, "
                f"got {len(data)} bytes")
        with self._lock:
            existing = self._chunks.get(key)
            if existing is not None:
                return existing
            self._chunks[key] = data
            return data

    def put_tiles(self, coords, tiles: bytes, *, tolerance: int = 0,
                  attempts: int = 1) -> bytes:
        data = bytes(tiles)
        if len(data) != TILE_COUNT:
            raise ValueError(f"tiles must be {TILE_COUNT} bytes, got {len(data)}")
        return self.put_payload(coords, data, tolerance=tolerance,
                                attempts=attempts)

    def update_settings(self, settings: dict) -> None:
        # Ephemeral store: settings live in the hub/config, nothing persisted.
        pass

    def reset(self, world_identity=None, *, settings=None) -> None:
        with self._lock:
            self._chunks.clear()

    def stats(self) -> dict:
        with self._lock:
            count = len(self._chunks)
            nbytes = sum(len(v) for v in self._chunks.values())
        return {
            "chunks": count,
            "payload_bytes": nbytes,
            "bytes": nbytes,
        }

    def close(self) -> None:
        with self._lock:
            self._chunks.clear()


class ChunkStore:
    mode = "disk"

    def __init__(self, path: str | os.PathLike, world_identity: dict, *,
                 settings: dict | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._identity = _dumps(world_identity)
        self._payload_size = _payload_size_for(world_identity)
        self._settings = _dumps(settings) if settings is not None else None
        self._conn: sqlite3.Connection | None = None
        # Cached statistics: the event loop reads these without touching the
        # SQLite connection (or its lock), which can be held by the worker
        # thread during a slow commit on network filesystems.
        self._stats_count = 0
        self._file_bytes = 0
        self._wal_bytes = 0
        self._connect()
        self._check_identity()

    # -- connection / schema -----------------------------------------------
    def _connect(self) -> None:
        self._conn = sqlite3.connect(
            str(self.path), timeout=30.0, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                   cx INTEGER NOT NULL,
                   cy INTEGER NOT NULL,
                   cz INTEGER NOT NULL,
                   tiles BLOB NOT NULL,
                   tolerance INTEGER NOT NULL DEFAULT 0,
                   attempts INTEGER NOT NULL DEFAULT 1,
                   created REAL NOT NULL,
                   PRIMARY KEY (cx, cy, cz)
               ) WITHOUT ROWID"""
        )

    def _get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _check_identity(self) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._get_meta("world")
                version = self._get_meta("schema_version")
                count = self._get_meta("chunk_count")
                if existing is None:
                    if self._conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone():
                        raise StoreError(
                            f"{self.path}: chunks exist but the world identity is missing"
                        )
                    self._set_meta("world", self._identity)
                    self._set_meta("schema_version", str(SCHEMA_VERSION))
                    self._set_meta("chunk_count", "0")
                    if self._settings is not None:
                        self._set_meta("settings", self._settings)
                    self._stats_count = 0
                else:
                    if existing != self._identity:
                        raise StoreError(
                            f"{self.path} belongs to a different world configuration "
                            f"({existing}); start without world flags to resume it, "
                            f"pass matching flags, or use --reset-db to wipe it"
                        )
                    if version != str(SCHEMA_VERSION):
                        raise StoreError(
                            f"{self.path}: unsupported store schema {version!r}"
                        )
                    if count is None:
                        n = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                        self._set_meta("chunk_count", str(int(n)))
                        count = str(int(n))
                    if self._settings is not None:
                        self._set_meta("settings", self._settings)
                    self._stats_count = int(count or 0)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._refresh_file_stats()

    # -- chunk access -------------------------------------------------------
    def get_payload(self, coords) -> bytes | None:
        cx, cy, cz = coords
        with self._lock:
            row = self._conn.execute(
                "SELECT tiles FROM chunks WHERE cx=? AND cy=? AND cz=?",
                (int(cx), int(cy), int(cz)),
            ).fetchone()
            return None if row is None else bytes(row["tiles"])

    def get_tiles(self, coords) -> bytes | None:
        return self.get_payload(coords)

    def get_payload_many(self, coords) -> dict[tuple[int, int, int], bytes]:
        """Read several chunks in a few batched queries.

        Used by the server's disk-loading executor so a camera move does not
        issue one SQLite round-trip per chunk (which is very slow on FUSE).
        """
        wanted = list(dict.fromkeys(tuple(int(v) for v in c) for c in coords))
        if not wanted:
            return {}
        out: dict[tuple[int, int, int], bytes] = {}
        with self._lock:
            for start in range(0, len(wanted), 250):
                batch = wanted[start:start + 250]
                placeholders = ",".join("(?,?,?)" for _ in batch)
                params = [v for coord in batch for v in coord]
                rows = self._conn.execute(
                    "WITH wanted(cx,cy,cz) AS (VALUES " + placeholders + ") "
                    "SELECT c.cx,c.cy,c.cz,c.tiles FROM chunks c "
                    "JOIN wanted w ON c.cx=w.cx AND c.cy=w.cy AND c.cz=w.cz",
                    params,
                ).fetchall()
                for row in rows:
                    out[(int(row[0]), int(row[1]), int(row[2]))] = bytes(row[3])
        return out

    def get_tiles_many(self, coords) -> dict[tuple[int, int, int], bytes]:
        return self.get_payload_many(coords)

    def has_tiles(self, coords) -> bool:
        cx, cy, cz = coords
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM chunks WHERE cx=? AND cy=? AND cz=?",
                (int(cx), int(cy), int(cz)),
            ).fetchone()
            return row is not None

    def put_payload(self, coords, payload: bytes, *, tolerance: int = 0,
                    attempts: int = 1) -> bytes:
        """Store a chunk payload if absent; return the canonical payload."""
        cx, cy, cz = (int(v) for v in coords)
        data = bytes(payload)
        if len(data) not in PAYLOAD_SIZES:
            raise ValueError(
                f"payload must be {TILE_COUNT} tiles or {VOXEL_COUNT} voxels, "
                f"got {len(data)} bytes")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT tiles FROM chunks WHERE cx=? AND cy=? AND cz=?",
                    (cx, cy, cz),
                ).fetchone()
                if row is not None:
                    existing = bytes(row["tiles"])
                    self._conn.execute("COMMIT")
                    return existing
                self._conn.execute(
                    "INSERT INTO chunks(cx, cy, cz, tiles, tolerance, attempts, created) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (cx, cy, cz, data, int(tolerance), int(attempts), time.time()),
                )
                count = self._stats_count + 1
                self._set_meta("chunk_count", str(count))
                self._conn.execute("COMMIT")
                self._stats_count = count
                self._refresh_file_stats()
                return data
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def put_tiles(self, coords, tiles: bytes, *, tolerance: int = 0,
                  attempts: int = 1) -> bytes:
        """Store 512 WFC tile ids if absent; return the canonical tiles."""
        data = bytes(tiles)
        if len(data) != TILE_COUNT:
            raise ValueError(f"tiles must be {TILE_COUNT} bytes, got {len(data)}")
        return self.put_payload(coords, data, tolerance=tolerance,
                                attempts=attempts)

    def update_settings(self, settings: dict) -> None:
        """Persist updated runtime settings without touching canonical chunks."""
        data = _dumps(settings)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._settings = data
                self._set_meta("settings", data)
                self._conn.execute("COMMIT")
                self._refresh_file_stats()
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def reset(self, world_identity: dict, *, settings: dict | None = None) -> None:
        """Wipe the database file, recreate it and point it at a new world."""
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None
            for suffix in ("", "-wal", "-shm"):
                try:
                    Path(str(self.path) + suffix).unlink()
                except FileNotFoundError:
                    pass
            self._identity = _dumps(world_identity)
            self._payload_size = _payload_size_for(world_identity)
            self._settings = _dumps(settings) if settings is not None else None
            self._connect()
            self._check_identity()

    # -- stats / lifecycle --------------------------------------------------
    def _refresh_file_stats(self) -> None:
        """Update cached file sizes (called from the writer thread, never the loop)."""
        try:
            file_bytes = self.path.stat().st_size
        except OSError:
            file_bytes = 0
        try:
            wal_bytes = Path(str(self.path) + "-wal").stat().st_size
        except OSError:
            wal_bytes = 0
        self._file_bytes = file_bytes
        self._wal_bytes = wal_bytes

    def stats(self) -> dict:
        """Cheap storage stats from an in-memory snapshot (no I/O, no lock)."""
        count = self._stats_count
        file_bytes = self._file_bytes
        wal_bytes = self._wal_bytes
        return {
            "chunks": count,
            "payload_bytes": count * self._payload_size,
            "db_bytes": file_bytes,
            "wal_bytes": wal_bytes,
            "total_bytes": file_bytes + wal_bytes,
        }

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None
