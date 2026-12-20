"""Wire protocol helpers shared by the server and the browser client.

Control messages are JSON text frames.  Chunk payloads are binary frames:

    offset  size  field
    0       4     magic b"WCH1"
    4       4     cx, signed int32 little-endian
    8       4     cy
    12      4     cz
    16      4096  material ids (16x16x16, x-major: x*256 + y*16 + z)

See ``world-server/README.md`` for the full message list.
"""
from __future__ import annotations

import struct

CHUNK_MAGIC = b"WCH1"
CHUNK_SIDE = 16
CHUNK_VOXELS = CHUNK_SIDE ** 3
CHUNK_HEADER = struct.Struct("<4siii")
CHUNK_FRAME_SIZE = CHUNK_HEADER.size + CHUNK_VOXELS
PROTOCOL_VERSION = 1

# WebSocket close codes used before/around authentication.
CLOSE_AUTH_FAILED = 4401
CLOSE_BAD_REQUEST = 4400
CLOSE_AUTH_TIMEOUT = 4408
CLOSE_RATE_LIMITED = 4429


def valid_coord(coords) -> bool:
    return (
        isinstance(coords, (list, tuple))
        and len(coords) == 3
        and all(isinstance(v, int) and not isinstance(v, bool) and -32768 <= v <= 32767
                for v in coords)
    )


def palette_list(palette: dict[int, tuple[int, int, int]]) -> list[list[int]]:
    """Material id -> RGB as a 256-entry list for the JS renderer."""
    out = [[0, 0, 0] for _ in range(256)]
    for idx, rgb in palette.items():
        out[int(idx)] = list(rgb)
    return out


def pack_chunk(cx: int, cy: int, cz: int, payload: bytes) -> bytes:
    if len(payload) != CHUNK_VOXELS:
        raise ValueError(f"chunk payload must be {CHUNK_VOXELS} bytes")
    return CHUNK_HEADER.pack(CHUNK_MAGIC, int(cx), int(cy), int(cz)) + bytes(payload)


def unpack_chunk(frame: bytes) -> tuple[tuple[int, int, int], bytes]:
    if len(frame) != CHUNK_FRAME_SIZE:
        raise ValueError(f"bad chunk frame size {len(frame)}")
    magic, cx, cy, cz = CHUNK_HEADER.unpack_from(frame)
    if magic != CHUNK_MAGIC:
        raise ValueError("bad chunk frame magic")
    return (cx, cy, cz), frame[CHUNK_HEADER.size:]
