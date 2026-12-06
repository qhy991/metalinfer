"""Apple Silicon Metal device queries and architecture qualification helpers."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from typing import Iterable


@lru_cache(maxsize=1)
def device_info() -> dict[str, object]:
    """Return Metal device metadata (chip name, architecture string, memory).

    Queries MLX when installed, and falls back to macOS ``sysctl`` / ``ioreg``
    so PyTorch-only environments can still identify the Apple Silicon chip.
    """
    try:
        import mlx.core as mx  # type: ignore

        if hasattr(mx, "device_info"):
            return dict(mx.device_info())
        if hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
            return dict(mx.metal.device_info())
    except ImportError:
        pass

    info: dict[str, object] = {}
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if brand:
            info["device_name"] = brand
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            if '"gpu-generation"' in line or '"model"' in line:
                if '"model"' in line and "device_name" not in info:
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        info["device_name"] = parts[1].strip().strip('"')
            if '"metalPluginName"' in line:
                # e.g. "AGXMetalG17D" -> "applegpu_g17d"
                parts = line.split("=", 1)
                if len(parts) == 2:
                    plugin = parts[1].strip().strip('"')
                    if "G" in plugin:
                        idx = plugin.rfind("G")
                        info["architecture"] = "applegpu_" + plugin[idx:].lower()
    except Exception:
        pass
    return info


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
