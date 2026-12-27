"""Server and world configuration."""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from pathlib import Path

from wfc3d.layers import (
    ALL_CSG_PRESETS, csg_presets_for_mode, default_csg_preset,
)

# Settings that define a world and can be changed by the admin panel.  They are
# persisted in the SQLite store so a restart without world flags resumes the
# world the admin configured.
WORLD_MODES = ("wfc", "hybrid", "primitives", "pruned")
MAX_VIEW_RADIUS = 12.0
WORLD_DEFAULTS = {
    "preset": "caves",
    "field": "caverns",
    "mode": "wfc",
    "seed": 20260214,
    "solidity": 0.30,
    "attempts": 4,
    "csg_preset": "garden",
    "view_radius": 5.0,
    "memory_chunks": 2000,
    "lnh_chunks": 2000,
}
GENERATION_KEYS = ("preset", "field", "mode", "seed", "solidity", "attempts",
                   "csg_preset")
# Version of the LNH/CSG primitive geometry.  Bump when a CSG preset's output
# changes so old cached layer-mode chunks are not reused; WFC/hybrid identities
# stay byte-compatible with existing databases.
CSG_GEOMETRY_VERSION = 4
RUNTIME_KEYS = ("view_radius", "memory_chunks", "lnh_chunks")
WORLD_KEYS = GENERATION_KEYS + RUNTIME_KEYS


def world_identity_for(settings: dict) -> dict:
    """The part of the settings that determines canonical chunk contents."""
    s = {**WORLD_DEFAULTS, **settings}
    identity = {
        "preset": s["preset"],
        "field": s["field"],
        "seed": int(s["seed"]),
        "field_args": {"solidity": float(s["solidity"])},
        "attempts": int(s["attempts"]),
    }
    # Keep the legacy WFC identity byte-compatible with databases created
    # before layer modes existed; only non-default modes add a field.
    if s["mode"] != "wfc":
        identity["mode"] = s["mode"]
    if s["mode"] in ("primitives", "pruned"):
        # csg_preset only affects primitives/pruned; keep each mode's default
        # identity minimal while still distinguishing non-default presets.
        if s["csg_preset"] != default_csg_preset(s["mode"]):
            identity["csg_preset"] = s["csg_preset"]
        # All CSG presets are seeded hashed geometry; version every layer-mode
        # identity so old cached geometry is rejected when presets change.
        identity["csg_version"] = CSG_GEOMETRY_VERSION
    return identity


def resolve_world_settings(cli: dict, db_meta: dict | None) -> dict:
    """Merge explicit CLI world flags with the settings stored in the DB.

    * No DB yet: built-in defaults + CLI flags.
    * DB exists, no generation flags on the CLI: resume the DB world settings,
      with optional runtime-limit overrides (view radius / RAM / LNH).
    * DB exists and generation flags are given: they must describe the same
      world as the DB (otherwise the DB must be wiped with --reset-db).
    """
    cli = {k: cli.get(k) for k in WORLD_KEYS}
    if db_meta is None:
        out = {k: (cli[k] if cli[k] is not None else WORLD_DEFAULTS[k])
               for k in WORLD_KEYS}
        if cli["csg_preset"] is None:
            out["csg_preset"] = default_csg_preset(out["mode"])
        return out
    db_settings = {**WORLD_DEFAULTS,
                   **{k: v for k, v in db_meta.get("settings", {}).items()
                      if k in WORLD_KEYS}}
    db_identity = db_meta.get("identity") or world_identity_for(db_settings)
    gen_cli = {k: cli[k] for k in GENERATION_KEYS if cli[k] is not None}
    if gen_cli:
        candidate = {**db_settings, **gen_cli}
        if ("mode" in gen_cli and "csg_preset" not in gen_cli and
                candidate["csg_preset"] not in csg_presets_for_mode(
                    candidate["mode"])):
            candidate["csg_preset"] = default_csg_preset(candidate["mode"])
        if world_identity_for(candidate) != db_identity:
            raise ValueError(
                "the database belongs to a different world configuration "
                f"({db_identity}); start without world flags to resume it, pass "
                "matching flags, or use --reset-db to wipe it and start fresh"
            )
        base = candidate
    else:
        base = db_settings
        if (base["mode"] in ("primitives", "pruned") and
                base["csg_preset"] not in csg_presets_for_mode(base["mode"])):
            base["csg_preset"] = default_csg_preset(base["mode"])
    for k in RUNTIME_KEYS:
        if cli[k] is not None:
            base[k] = cli[k]
    return base


@dataclass
class Config:
    # Network / auth.  TLS is terminated by a reverse proxy (or explicitly
    # disabled for local/LAN use with allow_insecure).
    host: str = "127.0.0.1"
    port: int = 8765
    password: str = ""
    admin_password: str = ""
    allow_insecure: bool = False
    trusted_proxy: bool = False
    auth_timeout: float = 10.0
    auth_max_failures: int = 5
    auth_window: float = 60.0
    auth_lockout: float = 60.0

    # One shared world, fixed at startup.
    preset: str = "caves"
    field: str = "caverns"
    mode: str = "wfc"
    seed: int = 20260214
    solidity: float = 0.30
    attempts: int = 4
    csg_preset: str | None = None

    # View and storage limits.
    view_radius: float = 5.0
    memory_chunks: int = 2000
    lnh_chunks: int = 2000
    ephemeral: bool = False
    db_path: Path = dc_field(default_factory=lambda: Path("data/world.sqlite3"))

    # GPC worker.
    kernel_dir: Path = dc_field(default_factory=lambda: Path("kernel"))
    device: str | None = None
    build_kernel: bool = True

    # Scheduler / stats cadence.
    stats_interval: float = 1.0
    failure_cooldown: float = 30.0

    def __post_init__(self) -> None:
        self.port = int(self.port)
        self.seed = int(self.seed)
        self.solidity = float(self.solidity)
        self.attempts = int(self.attempts)
        self.view_radius = float(self.view_radius)
        self.memory_chunks = int(self.memory_chunks)
        self.lnh_chunks = int(self.lnh_chunks)
        self.db_path = Path(self.db_path)
        self.kernel_dir = Path(self.kernel_dir)
        if self.mode not in WORLD_MODES:
            raise ValueError("mode must be one of: " + ", ".join(WORLD_MODES))
        if self.csg_preset is None:
            self.csg_preset = default_csg_preset(self.mode)
        allowed = csg_presets_for_mode(self.mode)
        if self.csg_preset not in allowed:
            raise ValueError(
                f"csg_preset for mode {self.mode} must be one of: " +
                ", ".join(allowed))
        if self.csg_preset not in ALL_CSG_PRESETS:
            raise ValueError("csg_preset must be one of: " +
                             ", ".join(ALL_CSG_PRESETS))
        if not self.password:
            raise ValueError("a server password is required")
        if self.admin_password and self.admin_password == self.password:
            raise ValueError("the admin password must differ from the user password")
        if (not math.isfinite(self.view_radius)
                or self.view_radius < 0 or self.view_radius > MAX_VIEW_RADIUS):
            raise ValueError(
                f"view_radius must be a number between 0 and {MAX_VIEW_RADIUS:g}")
        if self.memory_chunks < 1:
            raise ValueError("memory_chunks must be at least 1")
        if self.lnh_chunks < 1:
            raise ValueError("lnh_chunks must be at least 1")
        if self.attempts < 1:
            raise ValueError("attempts must be at least 1")
        if self.auth_timeout <= 0:
            raise ValueError("auth_timeout must be positive")

    @property
    def field_args(self) -> dict:
        return {"solidity": self.solidity}

    def world_identity(self) -> dict:
        """Everything that determines which canonical chunks this DB holds."""
        return world_identity_for(self.persisted_settings())

    def persisted_settings(self) -> dict:
        return {k: getattr(self, k) for k in WORLD_KEYS}

    def public_world(self) -> dict:
        return {
            "preset": self.preset,
            "field": self.field,
            "mode": self.mode,
            "seed": self.seed,
            "solidity": self.solidity,
            "attempts": self.attempts,
            "csg_preset": self.csg_preset,
            "view_radius": self.view_radius,
            "memory_chunks": self.memory_chunks,
            "lnh_chunks": self.lnh_chunks,
            "ephemeral": self.ephemeral,
            "chunk_size": 16,
        }
