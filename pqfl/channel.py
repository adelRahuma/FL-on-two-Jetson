"""Helpers shared by client and server: wrap/unwrap Flower Parameters."""
from __future__ import annotations

from flwr.common import Parameters

from .crypto import Session
from .wire import TENSOR_TYPE_PLAIN, TENSOR_TYPE_SEALED, bytes_to_ndarrays, ndarrays_to_bytes


def wrap(arrays, session: Session | None, rnd: int) -> tuple[Parameters, int, int]:
    """Return (Parameters, plaintext_bytes, wire_bytes)."""
    pt = ndarrays_to_bytes(arrays)
    if session is None:
        return Parameters(tensors=[pt], tensor_type=TENSOR_TYPE_PLAIN), len(pt), len(pt)
    frame = session.seal(pt, rnd)
    return Parameters(tensors=[frame], tensor_type=TENSOR_TYPE_SEALED), len(pt), len(frame)


def seal_bytes(pt: bytes, session: Session | None, rnd: int) -> Parameters:
    if session is None:
        return Parameters(tensors=[pt], tensor_type=TENSOR_TYPE_PLAIN)
    return Parameters(tensors=[session.seal(pt, rnd)], tensor_type=TENSOR_TYPE_SEALED)


def unwrap(params: Parameters, session_lookup, rnd: int):
    """session_lookup: callable(frame) -> Session, or None for plaintext mode."""
    if len(params.tensors) != 1:
        raise ValueError(f"expected 1 tensor, got {len(params.tensors)}")
    blob = params.tensors[0]
    if params.tensor_type == TENSOR_TYPE_PLAIN:
        if session_lookup is not None:
            raise ValueError("received plaintext parameters while encryption is required")
        return bytes_to_ndarrays(blob)
    if params.tensor_type == TENSOR_TYPE_SEALED:
        if session_lookup is None:
            raise ValueError("received sealed parameters in plaintext mode")
        return bytes_to_ndarrays(session_lookup(blob).open(blob, rnd))
    raise ValueError(f"unknown tensor_type {params.tensor_type!r}")
