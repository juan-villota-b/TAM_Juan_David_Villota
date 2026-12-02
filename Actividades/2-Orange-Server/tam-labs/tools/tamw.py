"""Minimal reader for the TAMW tensor format (used by the reference scripts)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def read(path: Path) -> dict[str, np.ndarray]:
    blob = path.read_bytes()
    if blob[:4] != b"TAMW":
        raise ValueError(f"{path}: bad magic")
    _version, count = struct.unpack_from("<II", blob, 4)
    offset = 12
    out: dict[str, np.ndarray] = {}
    for _ in range(count):
        name_len = struct.unpack_from("<I", blob, offset)[0]
        offset += 4
        name = blob[offset : offset + name_len].decode()
        offset += name_len
        rank = struct.unpack_from("<I", blob, offset)[0]
        offset += 4
        dims = struct.unpack_from(f"<{rank}I", blob, offset)
        offset += 4 * rank
        total = int(np.prod(dims))
        out[name] = np.frombuffer(blob, dtype="<f4", count=total, offset=offset).reshape(dims)
        offset += 4 * total
    return out
