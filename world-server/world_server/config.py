"""Server and world configuration."""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from pathlib import Path

from wfc3d.density import FORCED_BIOME_FIELDS
from wfc3d.layers import (
    ALL_CSG_PRESETS, csg_presets_for_mode, default_csg_preset,
)

# Settings that define a world and can be changed by the admin panel.  They are
# persisted in the SQLite store so a restart without world flags resumes the
# world the admin configured.
WORLD_MODES = ("wfc", "hybrid", "primitives", "pruned")
WORLD_FORMATS = ("chunks", "morton", "wfc-tileset")
MORTON_WORLD_VERSION = 1
GRAPH_WORLD_VERSION = 1
HIER_VERSION = 1
MORTON_HIER_MODE = "hierarchical"
TILESET_GALLERY_VERSION = 1
TILESET_GALLERY_MODES = ("fine", "macro")
MAX_VIEW_RADIUS = 12.0
MAX_VIEW_HEIGHT = 12.0
WORLD_DEFAULTS = {
    "format": "chunks",
    "preset": "grove",
    "field": "caverns",
    "canopy": False,
    "biomes": False,
    "mode": "primitives",
    "seed": 20260214,
    "solidity": 0.30,
    "attempts": 4,
    "csg_preset": "spires",
    "view_radius": 5.0,
    "view_height": 5.0,
    "memory_chunks": 2000,
    "lnh_chunks": 2000,
}
GENERATION_KEYS = ("format", "preset", "field", "canopy", "biomes", "mode",
                   "seed", "solidity", "attempts", "csg_preset")
# Version of the LNH/CSG primitive geometry.  Bump when a CSG preset's output
# changes so old cached layer-mode chunks are not reused; WFC/hybrid identities
# stay byte-compatible with existing databases.
CSG_GEOMETRY_VERSION = 6
RUNTIME_KEYS = ("view_radius", "view_height", "memory_chunks", "lnh_chunks")
WORLD_KEYS = GENERATION_KEYS + RUNTIME_KEYS

# Fallback copies of the tiny wfc3d.morton contract.  They are only used when
# wfc3d.morton is not importable yet (e.g. lightweight unit tests that use fake
# generators); the real module is imported lazily whenever available.
_MORTON_FALLBACK_BASE_MODES = ("fields", "csg")
_GEN_MODE_FALLBACK_MODES = ("graph", "percolation", "regions")
_MORTON_FALLBACK_MODES = (_MORTON_FALLBACK_BASE_MODES +
                          _GEN_MODE_FALLBACK_MODES + (MORTON_HIER_MODE,))
_MORTON_FALLBACK_PRESETS = {
    "fields": ("hills", "caverns"),
    "csg": ("garden", "spires"),
    "graph": ("chambers", "bridges"),
    "percolation": ("caverns", "channels"),
    "regions": ("hills", "caverns"),
}


def morton_modes() -> tuple[str, ...]:
    modes: list[str] = []
    try:
        from wfc3d import morton
        modes.extend(morton.MORTON_MODES)
    except ImportError:
        modes.extend(_MORTON_FALLBACK_BASE_MODES)
    try:
        from wfc3d import gen_modes
        modes.extend(gen_modes.MORTON_MODES)
    except ImportError:
        modes.extend(_GEN_MODE_FALLBACK_MODES)
    if MORTON_HIER_MODE not in modes:
        modes.append(MORTON_HIER_MODE)
    # Preserve order while removing duplicates.
    return tuple(dict.fromkeys(modes))


def _is_gen_mode(mode: str) -> bool:
    try:
        from wfc3d import gen_modes
    except ImportError:
        return mode in _GEN_MODE_FALLBACK_MODES
    return gen_modes.is_generated_mode(mode)


def morton_presets_for_mode(mode: str) -> tuple[str, ...]:
    if mode == MORTON_HIER_MODE:
        return ()
    if _is_gen_mode(mode):
        try:
            from wfc3d import gen_modes
            return tuple(gen_modes.presets_for_mode(mode))
        except ImportError:
            return tuple(_MORTON_FALLBACK_PRESETS.get(mode, ()))
    try:
        from wfc3d import morton
    except ImportError:
        return tuple(_MORTON_FALLBACK_PRESETS.get(mode, ()))
    return tuple(morton.morton_presets_for_mode(mode))


def default_morton_mode() -> str:
    modes = morton_modes()
    return modes[0] if modes else "fields"


def modes_for_format(format_: str = "chunks") -> tuple[str, ...]:
    if format_ == "morton":
        return morton_modes()
    if format_ == "wfc-tileset":
        return TILESET_GALLERY_MODES
    return WORLD_MODES


def default_mode_for(format_: str = "chunks") -> str:
    if format_ == "morton":
        return default_morton_mode()
    if format_ == "wfc-tileset":
        return TILESET_GALLERY_MODES[0]
    return "primitives"


def mode_uses_biomes(format_: str = "chunks", mode: str = "wfc") -> bool:
    """Whether regional biome variation affects ``mode``/``format_``."""
    if format_ == "morton":
        return mode == MORTON_HIER_MODE
    if format_ == "wfc-tileset":
        return False
    return mode in ("wfc", "hybrid")


def field_forces_biomes(field: str | None) -> bool:
    """Fields such as ``mixed`` always blend biomes."""
    return field in FORCED_BIOME_FIELDS


def all_world_modes() -> tuple[str, ...]:
    out = list(WORLD_MODES)
    for mode in (*morton_modes(), *TILESET_GALLERY_MODES):
        if mode not in out:
            out.append(mode)
    return tuple(out)


def csg_presets_for_mode_format(mode: str,
                                format_: str = "chunks") -> tuple[str, ...]:
    if format_ == "morton":
        return morton_presets_for_mode(mode)
    if format_ == "wfc-tileset":
        return ()
    return tuple(csg_presets_for_mode(mode))


def default_csg_preset_for(mode: str, format_: str = "chunks") -> str:
    if format_ == "wfc-tileset":
        # Gallery worlds have no CSG preset; keep a hidden default for the
        # shared persisted settings shape.
        return "garden"
    if format_ == "morton":
        if mode == MORTON_HIER_MODE:
            # Hierarchical Morton mode has no CSG preset; keep a hidden
            # default for the shared persisted settings shape.
            return "garden"
        if _is_gen_mode(mode):
            try:
                from wfc3d import gen_modes
                return str(gen_modes.default_preset(mode))
            except ImportError:
                presets = morton_presets_for_mode(mode)
                return presets[0] if presets else "hills"
        try:
            from wfc3d import morton
        except ImportError:
            presets = morton_presets_for_mode(mode)
            return presets[0] if presets else "hills"
        return str(morton.default_morton_preset(mode))
    if mode == "primitives":
        return "spires"
    return default_csg_preset(mode)


def all_csg_presets_for_format(format_: str = "chunks") -> tuple[str, ...]:
    if format_ == "wfc-tileset":
        return ()
    if format_ == "morton":
        out: list[str] = []
        for mode in morton_modes():
            for preset in morton_presets_for_mode(mode):
                if preset not in out:
                    out.append(preset)
        return tuple(out)
    return tuple(ALL_CSG_PRESETS)


def all_csg_presets() -> tuple[str, ...]:
    out = list(ALL_CSG_PRESETS)
    for preset in all_csg_presets_for_format("morton"):
        if preset not in out:
            out.append(preset)
    return tuple(out)


def world_identity_for(settings: dict) -> dict:
    """The part of the settings that determines canonical chunk contents.

    Legacy ``chunks``/``wfc`` identities omit ``mode``; layer modes add
    ``mode``/``csg_version``.  Morton ``fields``/``csg`` keep their existing
    identity; Morton ``hierarchical`` adds field/attempts plus
    ``hier_version`` and has no CSG preset.
    """
    s = {**WORLD_DEFAULTS, **settings}
    fmt = s.get("format") or "chunks"
    if fmt == "wfc-tileset":
        mode = s.get("mode")
        if mode not in modes_for_format(fmt):
            mode = default_mode_for(fmt)
        return {
            "format": "wfc-tileset",
            "preset": s["preset"],
            "mode": mode,
            "gallery_version": TILESET_GALLERY_VERSION,
        }
    if fmt == "morton":
        mode = s.get("mode")
        if mode not in morton_modes():
            mode = default_morton_mode()
        if mode == MORTON_HIER_MODE:
            identity = {
                "format": "morton",
                "preset": s["preset"],
                "field": s["field"],
                "seed": int(s["seed"]),
                "field_args": {"solidity": float(s["solidity"])},
                "attempts": int(s["attempts"]),
                "mode": mode,
                "hier_version": HIER_VERSION,
            }
            if s.get("biomes") or field_forces_biomes(s.get("field")):
                identity["biomes"] = True
            return identity
        allowed = morton_presets_for_mode(mode)
        csg_preset = s.get("csg_preset")
        if csg_preset not in allowed:
            csg_preset = default_csg_preset_for(mode, "morton")
        identity = {
            "format": "morton",
            "preset": s["preset"],
            "seed": int(s["seed"]),
            "field_args": {"solidity": float(s["solidity"])},
            "mode": mode,
            "csg_preset": csg_preset,
        }
        if _is_gen_mode(mode):
            # Experimental graph-native modes have their own versioned
            # identity; fields/csg keep their byte-compatible identity.
            identity["graph_version"] = GRAPH_WORLD_VERSION
        else:
            identity["morton_version"] = MORTON_WORLD_VERSION
        return identity
    identity = {
        "preset": s["preset"],
        "field": s["field"],
        "seed": int(s["seed"]),
        "field_args": {"solidity": float(s["solidity"])},
        "attempts": int(s["attempts"]),
    }
    # Keep the legacy WFC identity byte-compatible with databases created
    # before layer modes existed; only non-default modes add a field.  The
    # legacy field="canopy" implies the overlay, so it keeps its old identity.
    if s.get("canopy") and s["field"] != "canopy":
        identity["canopy"] = True
    if (s.get("biomes") or field_forces_biomes(s.get("field"))) \
            and s["mode"] in ("wfc", "hybrid"):
        identity["biomes"] = True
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


def _normalize_choices(settings: dict, *, format_changed: bool,
                       mode_explicit: bool, csg_explicit: bool) -> dict:
    """Fill a compatible mode/csg_preset for ``settings['format']``.

    Used by CLI/DB merging; admin patches validate explicit values instead of
    silently replacing them.
    """
    s = dict(settings)
    fmt = s.get("format") or "chunks"
    if fmt not in WORLD_FORMATS:
        raise ValueError("format must be one of: " + ", ".join(WORLD_FORMATS))
    s["format"] = fmt
    modes = modes_for_format(fmt)
    if mode_explicit:
        if s.get("mode") not in modes:
            raise ValueError("mode must be one of: " + ", ".join(modes))
    elif s.get("mode") not in modes:
        s["mode"] = default_mode_for(fmt)
    allowed = csg_presets_for_mode_format(s["mode"], fmt)
    if not allowed:
        # Modes without CSG presets (Morton hierarchical) ignore/hide it.
        s["csg_preset"] = default_csg_preset_for(s["mode"], fmt)
    elif csg_explicit:
        if s.get("csg_preset") not in allowed:
            raise ValueError(
                f"csg_preset for mode {s['mode']} must be one of: " +
                ", ".join(allowed))
    elif format_changed or s.get("csg_preset") not in allowed:
        s["csg_preset"] = default_csg_preset_for(s["mode"], fmt)
    if not mode_uses_biomes(fmt, s["mode"]):
        s["biomes"] = False
    elif field_forces_biomes(s.get("field")):
        s["biomes"] = True
    return s


def resolve_world_settings(cli: dict, db_meta: dict | None) -> dict:
    """Merge explicit CLI world flags with the settings stored in the DB.

    * No DB yet: built-in defaults + CLI flags.
    * DB exists, no generation flags on the CLI: resume the DB world settings,
      with optional runtime-limit overrides (view radius/height / RAM / LNH).
    * DB exists and generation flags are given: they must describe the same
      world as the DB (otherwise the DB must be wiped with --reset-db).
    """
    cli = {k: cli.get(k) for k in WORLD_KEYS}
    if cli["format"] is not None and cli["format"] not in WORLD_FORMATS:
        raise ValueError("format must be one of: " + ", ".join(WORLD_FORMATS))
    if db_meta is None:
        out = {k: (cli[k] if cli[k] is not None else WORLD_DEFAULTS[k])
               for k in WORLD_KEYS}
        if cli["mode"] is None:
            out["mode"] = default_mode_for(out["format"])
        elif out["mode"] not in modes_for_format(out["format"]):
            raise ValueError(
                "mode must be one of: " +
                ", ".join(modes_for_format(out["format"])))
        allowed = csg_presets_for_mode_format(out["mode"], out["format"])
        if not allowed:
            out["csg_preset"] = default_csg_preset_for(
                out["mode"], out["format"])
        elif cli["csg_preset"] is None:
            out["csg_preset"] = default_csg_preset_for(
                out["mode"], out["format"])
        elif out["csg_preset"] not in allowed:
            raise ValueError(
                f"csg_preset for mode {out['mode']} must be one of: " +
                ", ".join(allowed))
        if not mode_uses_biomes(out["format"], out["mode"]):
            out["biomes"] = False
        elif field_forces_biomes(out["field"]):
            out["biomes"] = True
        return out
    db_settings = {**WORLD_DEFAULTS,
                   **{k: v for k, v in db_meta.get("settings", {}).items()
                      if k in WORLD_KEYS}}
    db_identity = db_meta.get("identity") or world_identity_for(db_settings)
    gen_cli = {k: cli[k] for k in GENERATION_KEYS if cli[k] is not None}
    if gen_cli:
        candidate = {**db_settings, **gen_cli}
        format_changed = ("format" in gen_cli and
                          gen_cli["format"] != db_settings["format"])
        candidate = _normalize_choices(
            candidate, format_changed=format_changed,
            mode_explicit="mode" in gen_cli,
            csg_explicit="csg_preset" in gen_cli,
        )
        if world_identity_for(candidate) != db_identity:
            raise ValueError(
                "the database belongs to a different world configuration "
                f"({db_identity}); start without world flags to resume it, pass "
                "matching flags, or use --reset-db to wipe it and start fresh"
            )
        base = candidate
    else:
        base = _normalize_choices(
            db_settings, format_changed=False, mode_explicit=False,
            csg_explicit=False)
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
    format: str = "chunks"
    preset: str = "grove"
    field: str = "caverns"
    canopy: bool = False
    biomes: bool = False
    mode: str | None = None
    seed: int = 20260214
    solidity: float = 0.30
    attempts: int = 4
    csg_preset: str | None = None

    # View and storage limits.
    view_radius: float = 5.0
    view_height: float = 5.0
    memory_chunks: int = 2000
    lnh_chunks: int = 2000
    ephemeral: bool = True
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
        self.view_height = float(self.view_height)
        self.memory_chunks = int(self.memory_chunks)
        self.lnh_chunks = int(self.lnh_chunks)
        self.db_path = Path(self.db_path)
        self.kernel_dir = Path(self.kernel_dir)
        if not isinstance(self.canopy, bool):
            raise ValueError("canopy must be a boolean")
        if not isinstance(self.biomes, bool):
            raise ValueError("biomes must be a boolean")
        if self.format not in WORLD_FORMATS:
            raise ValueError("format must be one of: " +
                             ", ".join(WORLD_FORMATS))
        modes = modes_for_format(self.format)
        if self.mode is None:
            self.mode = default_mode_for(self.format)
        if self.mode not in modes:
            raise ValueError("mode must be one of: " + ", ".join(modes))
        if not mode_uses_biomes(self.format, self.mode):
            self.biomes = False
        elif field_forces_biomes(self.field):
            self.biomes = True
        allowed = csg_presets_for_mode_format(self.mode, self.format)
        if not allowed:
            # Modes without CSG presets (Morton hierarchical) do not require
            # one; normalise to the hidden default.
            self.csg_preset = default_csg_preset_for(self.mode, self.format)
        else:
            if self.csg_preset is None:
                self.csg_preset = default_csg_preset_for(self.mode, self.format)
            if self.csg_preset not in allowed:
                raise ValueError(
                    f"csg_preset for mode {self.mode} must be one of: " +
                    ", ".join(allowed))
        if not self.password:
            raise ValueError("a server password is required")
        if self.admin_password and self.admin_password == self.password:
            raise ValueError("the admin password must differ from the user password")
        if (not math.isfinite(self.view_radius)
                or self.view_radius < 0 or self.view_radius > MAX_VIEW_RADIUS):
            raise ValueError(
                f"view_radius must be a number between 0 and {MAX_VIEW_RADIUS:g}")
        if (not math.isfinite(self.view_height)
                or self.view_height < 0 or self.view_height > MAX_VIEW_HEIGHT):
            raise ValueError(
                f"view_height must be a number between 0 and {MAX_VIEW_HEIGHT:g}")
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
            "format": self.format,
            "preset": self.preset,
            "field": self.field,
            "canopy": self.canopy,
            "biomes": self.biomes,
            "mode": self.mode,
            "seed": self.seed,
            "solidity": self.solidity,
            "attempts": self.attempts,
            "csg_preset": self.csg_preset,
            "view_radius": self.view_radius,
            "view_height": self.view_height,
            "memory_chunks": self.memory_chunks,
            "lnh_chunks": self.lnh_chunks,
            "ephemeral": self.ephemeral,
            "chunk_size": 16,
        }
