"""Apple Silicon Metal device queries and architecture qualification helpers."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import mlx.core as mx


@lru_cache(maxsize=1)
def device_info() -> dict[str, object]:
    """Return MLX Metal device metadata (chip name, architecture string, memory)."""
    if hasattr(mx, "device_info"):
        return dict(mx.device_info())
    if hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
        return dict(mx.metal.device_info())
    return {}


def architecture() -> str:
    """Return Apple's GPU architecture family string (e.g. ``applegpu_g17d``)."""
    return str(device_info().get("architecture", ""))


def device_name() -> str:
    """Return the chip name reported by Metal (e.g. ``Apple M5 Ultra``)."""
    return str(device_info().get("device_name", "unknown"))


def is_qualified(architectures: Iterable[str]) -> bool:
    """Return True if the active GPU is in ``architectures`` (empty means any)."""
    allowed = tuple(architectures)
    return not allowed or architecture() in allowed
