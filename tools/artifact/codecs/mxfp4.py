"""Exact native MXFP4 codes and UE8M0 scales in the planes layout.

Payload: code plane (``N*K/2`` bytes, low nibble first), zero pad to the
256-byte plane alignment, then the natural (unswizzled) scale plane
(``N*K/32`` one-byte UE8M0 words). Every scale byte is valid verbatim
(``2^(byte-127)``); unlike NVFP4 there is no swizzle, no divisor, and no
128-row tile constraint.
"""

from __future__ import annotations

from typing import Sequence

import torch

from ..layouts import mxfp4_geometry
from ._tensor_bytes import (
    Payload,
    _exact_uint8_matrix,
    _payload_length,
    _payload_tensor,
)


def encode_mxfp4(
    packed_codes: torch.Tensor,
    scales: torch.Tensor,
    shape: Sequence[int],
) -> bytes:
    """Encode exact source MXFP4 words without numerical conversion."""

    geometry = mxfp4_geometry("mxfp4", shape)
    codes = _exact_uint8_matrix(
        packed_codes,
        (geometry.n, geometry.k // 2),
        "MXFP4 packed codes",
    )
    scale_words = _exact_uint8_matrix(
        scales,
        (geometry.n, geometry.groups_per_row),
        "MXFP4 scales",
    )
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    payload[
        geometry.scale_plane_offset : geometry.scale_plane_offset
        + geometry.scale_plane_bytes
    ] = scale_words.numpy().tobytes()
    return bytes(payload)


def decode_mxfp4_words(
    payload: Payload,
    shape: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exact packed code and natural scale words."""

    geometry = mxfp4_geometry("mxfp4", shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"MXFP4 payload has {_payload_length(payload)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = (
        raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k // 2)
    )
    scales = (
        raw[
            geometry.scale_plane_offset : geometry.scale_plane_offset
            + geometry.scale_plane_bytes
        ]
        .clone()
        .reshape(geometry.n, geometry.groups_per_row)
    )
    return codes, scales
