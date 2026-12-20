"""Metadata checks shared by MLX and PyTorch. Never read device values here."""
from __future__ import annotations

import math

from . import _projections


def lossless_geometry(weight, up, bf16):
    """Return output count, width, SIMD tile and whether to split gate and up."""
    if (weight.ndim != 2 or weight.dtype != bf16 or weight.shape[1] % 128
            or min(weight.shape) < 1 or (up is not None and (
                up.shape != weight.shape or up.dtype != weight.dtype))):
        raise ValueError("expected BF16 [N,K] weights with K divisible by 128")
    n, k = weight.shape
    if n * k * (1 if up is None else 2) > 2**31 - 1:
        raise ValueError("projection exceeds the 32-bit index range")
    tm, split = _projections.lossless_geometry(n, k, up is not None)
    return n, k, tm, split


def check_sampling(logits, temperature: float) -> None:
    if logits.ndim not in (1, 2) or min(logits.shape) < 1:
        raise ValueError(f"expected nonempty logits [V] or [R, V], got {logits.shape}")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")


def check_paged_decode(query, k_cache, v_cache, block_tables, context_lens, scale, splits) -> float:
    if query.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError(f"expected query [B, HQ, D] and matching KV caches [N, S, HKV, D], "
                         f"got {query.shape}, {k_cache.shape}, {v_cache.shape}")
    if query.dtype != k_cache.dtype or query.dtype != v_cache.dtype:
        raise ValueError("query, k_cache and v_cache must have the same dtype")
    batch, hq, dim = query.shape
    _, _, hkv, kv_dim = k_cache.shape
    if min(query.shape) < 1 or min(k_cache.shape) < 1 or dim != kv_dim or dim % 32 or dim > 512 or hq % hkv:
        raise ValueError(f"incompatible query and KV cache shapes: {query.shape}, {k_cache.shape}")
    if block_tables.ndim != 2 or block_tables.shape[0] != batch or block_tables.shape[1] < 1:
        raise ValueError(f"expected block_tables [{batch}, MAX_BLOCKS_PER_SEQ], got {block_tables.shape}")
    if context_lens.shape != (batch,):
        raise ValueError(f"expected context_lens [{batch}], got {context_lens.shape}")
    if type(splits) is not int or not 1 <= splits <= 256:
        raise ValueError("splits must be an integer in [1, 256]")
    if scale is not None and not math.isfinite(scale):
        raise ValueError("attention scale must be finite")
    return dim ** -0.5 if scale is None else scale


def check_gdn_prep(x, weight, hk, hv, dk, dv, eps, q_scale, k_scale) -> None:
    if x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[0] != 1) or min(x.shape) < 1:
        raise ValueError("expected nonempty GDN input [T, C] or [1, T, C]")
    if (any(type(d) is not int or d < 1 for d in (hk, hv, dk, dv))
            or hv % hk or dk % 32 or dv % 32):
        raise ValueError("GDN requires Hv divisible by Hk and positive head dimensions divisible by 32")
    channels = 2 * hk * dk + hv * dv
    if x.shape[-1] != channels:
        raise ValueError(f"gdn_fused_prep expects C={channels}, got {x.shape[-1]}")
    if (weight.ndim not in (2, 3) or weight.shape[0] != channels or weight.shape[1] < 1
            or (weight.ndim == 3 and weight.shape[2] != 1)):
        raise ValueError("expected GDN weights [C, taps] or [C, taps, 1]")
    if (not math.isfinite(eps) or eps <= 0 or not math.isfinite(k_scale)
            or (q_scale is not None and not math.isfinite(q_scale))):
        raise ValueError("GDN scales must be finite and eps must be finite and positive")


def check_h3_qkv(qkv, q_weight, k_weight, cosine, sine, heads, grouped, eps, norm_mode):
    if (type(heads) is not int or heads < 1 or type(grouped) is not bool or qkv.ndim != 2
            or qkv.shape[0] < 1 or qkv.shape[1] != 3 * heads * 128):
        raise ValueError("expected nonempty qkv [SEQ, 3 * num_heads * 128] and a boolean grouped")
    if math.prod(q_weight.shape) != 128 or math.prod(k_weight.shape) != 128:
        raise ValueError("expected 128 Q and K normalization weights")
    if (cosine.ndim != 2 or cosine.shape[0] != qkv.shape[0] or cosine.shape != sine.shape
            or not 1 <= cosine.shape[1] <= 64):
        raise ValueError("expected matching cosine and sine [SEQ, ROPE_HALF] with 1 <= ROPE_HALF <= 64")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("expected finite positive eps")
    if norm_mode not in ("h3", "mlx"):
        raise ValueError("norm_mode must be h3 or mlx")
    if norm_mode == "mlx" and cosine.shape[1] % 4:
        raise ValueError("norm_mode='mlx' requires ROPE_HALF divisible by 4")
    return "h3_qkv_rope_bf16_simd" if norm_mode == "mlx" else "h3_qkv_rope_bf16_coop"


def h3_adaln_config(residual, branch, gate, row_map, weight, modulation, gate_slot, shift_slot, scale_slot, eps):
    """Shared metadata for the BF16 and INT8 H3 modulation kernels."""
    if residual.ndim != 2 or residual.shape != branch.shape or min(residual.shape) <= 0:
        raise ValueError("expected matching nonempty residual and branch [rows, width]")
    rows, width = residual.shape
    if width > 5376 or math.prod(weight.shape) != width:
        raise ValueError("expected one normalization weight per column and width <= 5376")
    if (gate.ndim != 3 or gate.shape != modulation.shape or gate.shape[0] < 1 or gate.shape[2] != width
            or math.prod(row_map.shape) != rows):
        raise ValueError("expected matching modulation [conditions, slots, width] and one row_map ID per row")
    slots = gate.shape[1]
    if any(type(i) is not int or not 0 <= i < slots for i in (gate_slot, shift_slot, scale_slot)):
        raise ValueError(f"expected gate, shift and scale slots in [0, {slots})")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("expected finite positive eps")
    return (("ROWS", rows), ("WIDTH", width), ("SLOTS", slots),
            ("GATE_SLOT", gate_slot), ("SHIFT_SLOT", shift_slot), ("SCALE_SLOT", scale_slot))


def check_causal_conv(x, weight) -> None:
    if x.ndim != 3 or x.shape[0] != 1 or min(x.shape) < 1:
        raise ValueError(f"causal_depthwise_conv expects nonempty x [1, L, C], got {x.shape}")
    if weight.ndim != 2 or weight.shape[0] != x.shape[2] or weight.shape[1] < 1:
        raise ValueError(f"expected weight [{x.shape[2]}, K] with at least one tap, got {weight.shape}")


def check_attn_res(streams, query) -> None:
    if not 2 <= len(streams) <= 5:
        raise ValueError("attn_res expects two to five residual streams")
    shape = streams[0].shape
    if len(shape) not in (2, 3) or min(shape) == 0 or any(source.shape != shape for source in streams):
        raise ValueError("attn_res requires matching nonempty 2D or 3D streams")
    if query.ndim != 2 or not query.shape[0] or query.shape[1] != shape[-1]:
        raise ValueError(f"attn_res expects nonempty queries with width {shape[-1]}")


def check_moe_swiglu_scaled(y, expert_indices, global_scales) -> bool:
    if y.ndim < 2 or min(y.shape) == 0 or y.shape[-1] % 2:
        raise ValueError(f"moe_swiglu_scaled expects nonempty [..., 2*I], got {y.shape}")
    if (expert_indices is None) != (global_scales is None):
        raise ValueError("expert_indices and global_scales must be supplied together")
    if expert_indices is None:
        return False
    if math.prod(expert_indices.shape) != math.prod(y.shape[:-1]) or not math.prod(global_scales.shape):
        raise ValueError("expected one expert index per row and nonempty global_scales")
    return True
