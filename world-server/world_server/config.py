"""Server and world configuration."""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from pathlib import Path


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
    seed: int = 20260214
    solidity: float = 0.30
    attempts: int = 4

    # View and storage limits.
    view_radius: int = 1
    memory_chunks: int = 2000
    lnh_chunks: int = 2000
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
        self.view_radius = int(self.view_radius)
        self.memory_chunks = int(self.memory_chunks)
        self.lnh_chunks = int(self.lnh_chunks)
        self.db_path = Path(self.db_path)
        self.kernel_dir = Path(self.kernel_dir)
        if not self.password:
            raise ValueError("a server password is required")
        if self.admin_password and self.admin_password == self.password:
            raise ValueError("the admin password must differ from the user password")
        if self.view_radius < 0 or self.view_radius > 6:
            raise ValueError("view_radius must be between 0 and 6")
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
        return {
            "preset": self.preset,
            "field": self.field,
            "seed": self.seed,
            "field_args": self.field_args,
            "attempts": self.attempts,
        }

    def public_world(self) -> dict:
        return {
            "preset": self.preset,
            "field": self.field,
            "seed": self.seed,
            "solidity": self.solidity,
            "attempts": self.attempts,
            "view_radius": self.view_radius,
            "memory_chunks": self.memory_chunks,
            "lnh_chunks": self.lnh_chunks,
            "chunk_size": 16,
        }
