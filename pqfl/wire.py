"""Serialise model weights (list of numpy arrays) and wrap them in AEAD frames."""
from __future__ import annotations

import io
import struct

import numpy as np

TENSOR_TYPE_SEALED = "pqfl.sealed.v1"
TENSOR_TYPE_PLAIN = "pqfl.plain.v1"


def ndarrays_to_bytes(arrays: list[np.ndarray]) -> bytes:
    out = bytearray(struct.pack(">I", len(arrays)))
    for a in arrays:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
        b = buf.getvalue()
        out += struct.pack(">Q", len(b)) + b
    return bytes(out)


def bytes_to_ndarrays(data: bytes) -> list[np.ndarray]:
    (n,) = struct.unpack_from(">I", data, 0)
    off = 4
    arrays = []
    for _ in range(n):
        (ln,) = struct.unpack_from(">Q", data, off)
        off += 8
        arrays.append(np.load(io.BytesIO(data[off : off + ln]), allow_pickle=False))
        off += ln
    if off != len(data):
        raise ValueError("trailing bytes after weights")
    return arrays
