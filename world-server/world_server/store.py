"""Canonical, disk-backed chunk store (SQLite).

Chunks are immutable once generated: the first result for a coordinate is kept
forever, so eviction from the RAM cache or the kernel's LNH and server restarts
never change a chunk that a client has already seen.

Only the 512 tile ids are stored (voxels are derived on read), which keeps the
database small.  The store is shared between the event-loop thread (reads) and
the single GPC worker thread (writes); a lock serialises access to the SQLite
connection, and WAL keeps commits cheap.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA_VERSION = 1
TILE_COUNT = 512


class StoreError(RuntimeError):
    pass


class ChunkStore:
    def __init__(self, path: str | os.PathLike, world_identity: dict):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._identity = json.dumps(world_identity, sort_keys=True, separators=(",", ":"))
        self._conn = sqlite3.connect(
            str(self.path), timeout=30.0, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._check_identity()

    # -- schema / identity --------------------------------------------------
    def _init_schema(self) -> None:
        with self._lock:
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
                else:
                    if existing != self._identity:
                        raise StoreError(
                            f"{self.path} belongs to a different world configuration "
                            f"({existing}); use another --db or restore the matching "
                            f"preset/field/seed/solidity/attempts"
                        )
                    if version != str(SCHEMA_VERSION):
                        raise StoreError(
                            f"{self.path}: unsupported store schema {version!r}"
                        )
                    if count is None:
                        n = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                        self._set_meta("chunk_count", str(int(n)))
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    # -- chunk access -------------------------------------------------------
    def get_tiles(self, coords) -> bytes | None:
        cx, cy, cz = coords
        with self._lock:
            row = self._conn.execute(
                "SELECT tiles FROM chunks WHERE cx=? AND cy=? AND cz=?",
                (int(cx), int(cy), int(cz)),
            ).fetchone()
            return None if row is None else bytes(row["tiles"])

    def has_tiles(self, coords) -> bool:
        cx, cy, cz = coords
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM chunks WHERE cx=? AND cy=? AND cz=?",
                (int(cx), int(cy), int(cz)),
            ).fetchone()
            return row is not None

    def put_tiles(self, coords, tiles: bytes, *, tolerance: int = 0,
                  attempts: int = 1) -> bytes:
        """Store a chunk if absent; return the canonical tiles for the coord."""
        cx, cy, cz = (int(v) for v in coords)
        data = bytes(tiles)
        if len(data) != TILE_COUNT:
            raise ValueError(f"tiles must be {TILE_COUNT} bytes, got {len(data)}")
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
                count = int(self._get_meta("chunk_count") or 0)
                self._set_meta("chunk_count", str(count + 1))
                self._conn.execute("COMMIT")
                return data
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def reset(self, world_identity: dict) -> None:
        """Delete every chunk, point the DB at a new world and reclaim space."""
        identity = json.dumps(world_identity, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM chunks")
                self._set_meta("world", identity)
                self._set_meta("schema_version", str(SCHEMA_VERSION))
                self._set_meta("chunk_count", "0")
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._identity = identity
            # Make the on-disk size reflect the empty store again.
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            try:
                self._conn.execute("VACUUM")
            except sqlite3.Error:
                pass

    # -- stats / lifecycle --------------------------------------------------
    def stats(self) -> dict:
        """Cheap storage stats: one metadata read, two stats and one PRAGMA."""
        with self._lock:
            count = int(self._get_meta("chunk_count") or 0)
        wal_path = Path(str(self.path) + "-wal")
        try:
            wal_bytes = wal_path.stat().st_size
        except OSError:
            wal_bytes = 0
        try:
            file_bytes = self.path.stat().st_size
        except OSError:
            file_bytes = 0
        return {
            "chunks": count,
            "payload_bytes": count * TILE_COUNT,
            "db_bytes": file_bytes,
            "wal_bytes": wal_bytes,
            "total_bytes": file_bytes + wal_bytes,
        }

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
