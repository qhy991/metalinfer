"""Apple Silicon Metal device queries and architecture qualification helpers."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from typing import Iterable


G16G = "applegpu_g16g"
G17D = "applegpu_g17d"
MLX_VERSION = "0.32.5"
MLX_LM_VERSION = "0.32.2"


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


def mlx_lm_compatible(mlx_version: str, mlx_lm_version: str) -> bool:
    """The cache state layout is version-specific even on other devices."""
    return (mlx_version, mlx_lm_version) == (MLX_VERSION, MLX_LM_VERSION)


def is_g17d() -> bool:
    """Hardware-only geometry choices also apply to hosts without MLX."""
    return architecture() == G17D


def is_g17d_mlx(version: str) -> bool:
    """Match the runtime used for version-sensitive g17d measurements."""
    return version == MLX_VERSION and is_g17d()


def is_m4() -> bool:
    return architecture() == G16G and device_name() == "Apple M4"


_PAGED_SPLITS_G16G = {
    (1, 8, 2, 256, 2048): 4,
    (1, 8, 2, 256, 8192): 4,
    (1, 16, 8, 128, 8192): 2,
    (1, 48, 8, 128, 2048): 4,
    (1, 48, 8, 128, 8192): 4,
    (1, 48, 8, 128, 16384): 4,
    (4, 32, 4, 128, 2048): 2,
    (4, 32, 4, 128, 8192): 4,
}

_PAGED_SPLITS_G17D = {
    (1, 8, 2, 256, 2048): 16,
    (1, 8, 2, 256, 8192): 32,
    (1, 8, 2, 256, 16384): 32,
    (1, 16, 8, 128, 2048): 8,
    (1, 16, 8, 128, 8192): 16,
    (1, 16, 8, 128, 16384): 16,
    (1, 48, 8, 128, 8192): 16,
    (4, 32, 4, 128, 2048): 8,
    (4, 32, 4, 128, 8192): 16,
}


def paged_splits(query_shape, cache_shape, max_blocks: int, mlx_version: str) -> int:
    """Select a measured split count for an MLX BF16 paged decode."""
    _, block_size, hkv, _ = cache_shape
    if block_size != 16 or mlx_version != MLX_VERSION:
        return 1
    arch = architecture()
    if arch == G17D:
        profile = _PAGED_SPLITS_G17D
    elif is_m4():
        profile = _PAGED_SPLITS_G16G
    else:
        return 1
    batch, hq, dim = query_shape
    capacity_tokens = max_blocks * block_size
    return profile.get((batch, hq, hkv, dim, capacity_tokens), 1)


def gdn_prefill_lanes(batch, length, hk, hv, mlx_version: str, *, fp32: bool) -> int:
    if (fp32 and (batch, hk, hv) == (1, 16, 32) and length in (128, 1024, 2048)
            and is_g17d_mlx(mlx_version)):
        return 8
    return 4


_QSA_INDEXER_ROWS = (512, 2048, 4096, 8192)


def qsa_indexer_mpp(rows, keys, implementation: str, mlx_version: str, *,
                    compression: int, first_query: int) -> bool:
    if rows % 32 or keys % 64:
        return False
    if implementation == "mpp":
        return True
    return (implementation == "auto" and compression == 4 and first_query == 0
            and rows in _QSA_INDEXER_ROWS and keys == rows // compression and is_g17d_mlx(mlx_version))


def qsa_mask_groups(blocks: int) -> int:
    limit = 32 if blocks > 2048 and is_g17d() else 8
    return min(limit, (blocks + 255) // 256)


def qsa_fused_rotation(mlx_version: str, *, on_gpu: bool) -> bool:
    """Use one qualification for both Q/K and index heads to preserve BF16 rounding."""
    return on_gpu and is_g17d_mlx(mlx_version)


def qsa_splits(length: int) -> int:
    """Partition count affects rounding of the BF16 partials."""
    if length >= 65536:
        return 1024
    return 512 if length >= 16384 else 128


def qsa_attention_splits(length, hq, hk, scale, mlx_version: str, *, masked: bool, on_gpu: bool) -> int | None:
    """None selects stock MLX attention outside the qualified decode range."""
    eligible = 2048 <= length <= 131072 if masked else 1024 <= length < 16384
    if (eligible and (hq, hk) == (16, 2) and scale == 0.0625
            and on_gpu and is_g17d_mlx(mlx_version)):
        return qsa_splits(length)
    return None


def moe_fused_dot(rows, top_k, bits, group_size, k, n_out, mlx_version: str, *,
                  experts: int, shared: bool, bf16: bool) -> bool:
    return (shared and bf16 and experts == 384 and rows in (6, 8, 12, 16) and top_k == 8
            and (bits, group_size) == (4, 16) and (k, n_out) in ((4608, 4608), (2304, 4608))
            and is_g17d_mlx(mlx_version))


def moe_shared_bank(gate_shape, ids_shape, mlx_version: str, *, fp8: bool) -> bool:
    experts, top_k = (256, 8) if fp8 else (160, 16)
    return (gate_shape == (experts, 512, 2048) and ids_shape == (8, top_k)
            and is_g17d_mlx(mlx_version))


def hyper_mix_mpp(rows: int, mlx_version: str, *, on_gpu: bool) -> bool:
    return rows in (128, 256, 512, 1024, 2048, 4096) and on_gpu and is_g17d_mlx(mlx_version)


def project_qk_mpp(batch, length, width, hq, hk, rotary, mlx_version: str) -> bool:
    return ((batch, hk, rotary) == (1, 8, 128)
            and (length, width, hq) in ((4096, 4096, 32), (2048, 5120, 64), (4096, 5120, 64))
            and is_g17d_mlx(mlx_version))


_GREEDY_LAYOUTS = {
    (248320, 1024), (248100, 1024), (151936, 1024),
    (130560, 2048), (151936, 2048), (248320, 2048),
}


def greedy_screen(shape, implementation: str, mlx_version: str, *, on_gpu: bool) -> tuple[int, bool] | None:
    """Return the screening bit width and default column grouping, or use full projection."""
    if implementation == "full" or (implementation == "auto" and shape not in _GREEDY_LAYOUTS):
        return None
    vocab, width = shape
    if width in (1024, 2048) and 4096 <= vocab <= 262144 and on_gpu and is_g17d_mlx(mlx_version):
        return (4 if width == 1024 else 5), shape == (151936, 2048)
    return None


_M4_TOPK_VOCABS = (130560, 151936, 248320)
_M4_TOPK_MODES = {(20, 1.0): "fused", (20, 0.95): "parallel", (40, 0.95): "parallel", (64, 0.95): "parallel"}

# See topk-{mass,ocr,adaptive}-g17d.json and nucleus-g17d.json.
_PARALLEL_VOCABS = (130560, 151936, 201024, 248100, 248320)
_RADIX_SETTINGS = ((0.95, 1.0), (0.95, 0.6), (0.9, 0.7))


def topk_selection(rows: int, vocab: int, k: int | None, p: float, mlx_version: str, *,
                   fp32: bool, temperature: float = 1.0) -> str:
    """Choose the automatic sampler for BF16, FP16 or FP32 logits."""
    arch = architecture()
    measured_version = mlx_version == MLX_VERSION
    if arch != G17D:
        if measured_version and fp32 and rows == 1 and vocab in _M4_TOPK_VOCABS and is_m4():
            return _M4_TOPK_MODES.get((k, p), "full")
        return "full"
    if (k is None and rows == 1 and vocab in _PARALLEL_VOCABS
            and (p, temperature) in _RADIX_SETTINGS and measured_version):
        return "radix"
    # See evidence/receipts/topk{,-merge,-mass}-g17d.json.
    if not fp32:
        return "full"
    if k == 40 and p in (0.95, 1.0) and (rows, vocab) in ((4, 16384), (1, 131072), (4, 131072)):
        if p == 0.95 and vocab == 131072 and measured_version:
            return "parallel"
        return "fused"
    if (rows == 1 and vocab in _PARALLEL_VOCABS and measured_version
            and k in (20, 40, 50, 64) and p in (0.9, 0.95, 1.0)):
        return "parallel" if p < 1.0 else "fused"
    if rows == 1 and k == 20 and p == 0.95 and vocab in (151936, 201024, 248320):
        return "fused"
    return "full"
