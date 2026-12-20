"""Drop-in PyTorch MPS Metal kernel wrappers backed by MetalInfer's MSL library.

Supports both functional (allocating output tensors) and true zero-copy in-place
(`inout`) operations such as `paged_kv_write`.
"""
from __future__ import annotations

from typing import Optional

import torch

from .. import _contracts
from .._validation import (check_attn_res, check_causal_conv, check_gdn_prep, check_h3_qkv,
                           check_moe_swiglu_scaled, check_paged_decode, check_sampling, h3_adaln_config)
from ._mps_loader import compile_mps_kernel, dispatch, dtype_to_msl, ensure_mps_contiguous, scalar_f32, scalar_i32, read_include


def paged_kv_write(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """True in-place PagedAttention KV-cache scatter (zero-copy mutation).

    Uses ``kernels/gpu/paged_kv_write.metal``.
    Mutates ``k_cache`` and ``v_cache`` (shape ``[NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM]``)
    directly in place at slots given by ``slot_mapping`` (``[NUM_TOKENS]`` int32; ``< 0`` skipped).
    Returns ``(k_cache, v_cache)`` with unchanged storage pointers.
    """
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError(f"expected key/value [NUM_TOKENS, HKV, HEAD_DIM], got {key.shape} / {value.shape}")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError(f"expected k_cache/v_cache [NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM], got {k_cache.shape}")
    if not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("k_cache and v_cache must be contiguous for true in-place writes")
    if k_cache.device.type != "mps" or v_cache.device.type != "mps":
        raise ValueError("k_cache and v_cache must be on device 'mps'")

    num_tokens, hkv, head_dim = key.shape
    _, block_size, hkv_c, d_c = k_cache.shape
    if slot_mapping.shape != (num_tokens,):
        raise ValueError(f"expected slot_mapping [{num_tokens}], got {slot_mapping.shape}")
    if (hkv_c != hkv or d_c != head_dim
            or not (key.dtype == value.dtype == k_cache.dtype == v_cache.dtype)):
        raise ValueError("key/value shape or dtype mismatch with k_cache/v_cache")

    k_in = ensure_mps_contiguous(key, "key")
    v_in = ensure_mps_contiguous(value, "value")
    slots = ensure_mps_contiguous(slot_mapping.to(torch.int32), "slot_mapping")
    msl_t = dtype_to_msl(k_in.dtype)

    fn = compile_mps_kernel(
        "metalinfer_paged_kv_write",
        "paged_kv_write.metal",
        input_specs=(("key", msl_t), ("value", msl_t), ("slot_mapping", "int")),
        mutable_specs=(("k_cache", msl_t), ("v_cache", msl_t)),
        templates=(
            ("T", "dtype", msl_t),
            ("NUM_TOKENS", "int", num_tokens),
            ("HKV", "int", hkv),
            ("HEAD_DIM", "int", head_dim),
            ("BLOCK_SIZE", "int", block_size),
        ),
    )
    fn(
        k_in,
        v_in,
        slots,
        k_cache,
        v_cache,
        threads=(head_dim, hkv, num_tokens),
        group_size=(min(head_dim, 256), 1, 1),
    )
    return k_cache, v_cache


def paged_attention_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: Optional[float] = None,
    splits: int = 1,
) -> torch.Tensor:
    """8-SIMD-group online-softmax GQA PagedAttention decode on PyTorch MPS.

    ``splits=1`` uses one dispatch. Larger values (up to 256) stripe the
    context and reduce FP32 partials, using 4 * B * HQ * splits * (D + 2)
    bytes of scratch. The reduction order can change rounding.
    Empty contexts give zero. Head dimensions must be multiples of 32 up to 512.
    Page IDs outside the physical pool are ignored.
    """
    sc = check_paged_decode(query, k_cache, v_cache, block_tables, context_lens, scale, splits)
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("expected BF16, F16 or F32 query dtype")
    batch, hq, dim = query.shape
    _, block_size, hkv, _ = k_cache.shape
    passes = _contracts.paged_decode(batch, hq, hkv, dim, block_size, block_tables.shape[1],
                                     splits, query.dtype, torch.float32)
    result, = dispatch(
        passes[0], query=ensure_mps_contiguous(query, "query"),
        k_cache=ensure_mps_contiguous(k_cache, "k_cache"),
        v_cache=ensure_mps_contiguous(v_cache, "v_cache"),
        block_tables=ensure_mps_contiguous(block_tables.to(torch.int32), "block_tables"),
        context_lens=ensure_mps_contiguous(context_lens.to(torch.int32), "context_lens"),
        scale=scalar_f32(sc),
    )
    if len(passes) == 2:
        result, = dispatch(passes[1], partials=result)
    return result


def h3_quantize_bf16_int8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row symmetric BF16 -> INT8 quantizer on PyTorch MPS.

    Uses ``kernels/gpu/h3_quantize_bf16_int8_rows.metal``.
    """
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError(f"expected 2D [ROWS, WIDTH], got {x.shape}")
    spec = _contracts.h3_quantize(*x.shape, torch.int8, torch.float32)
    return dispatch(spec, input=ensure_mps_contiguous(x.to(torch.bfloat16), "x"))


def h3_qkv_rope_bf16(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    *,
    num_heads: int,
    grouped: bool = False,
    eps: float = 1e-6,
    norm_mode: str = "h3",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cooperative BF16 QKV split + Q/K RMSNorm + split-half RoPE (D=128) on PyTorch MPS.

    The default ``norm_mode="h3"`` retains serial FP32 accumulation.
    ``"mlx"`` uses a parallel reduction and BF16 rounding before and after
    the norm weight. It requires a rotary half width divisible by four.
    """
    name = check_h3_qkv(qkv, q_weight, k_weight, rope_cos, rope_sin, num_heads, grouped, eps, norm_mode)
    spec = _contracts.h3_qkv(name, qkv.shape[0], num_heads, rope_cos.shape[1], grouped, torch.bfloat16)
    return dispatch(
        spec, qkv=ensure_mps_contiguous(qkv.to(torch.bfloat16), "qkv"),
        q_weight=ensure_mps_contiguous(q_weight.to(torch.bfloat16), "q_weight"),
        k_weight=ensure_mps_contiguous(k_weight.to(torch.bfloat16), "k_weight"),
        rope_cos=ensure_mps_contiguous(rope_cos.to(torch.bfloat16), "rope_cos"),
        rope_sin=ensure_mps_contiguous(rope_sin.to(torch.bfloat16), "rope_sin"), eps=scalar_f32(eps),
    )


def _h3_adaln(residual, branch, gate, row_map, weight, modulation,
              gate_slot, shift_slot, scale_slot, eps, *, quantize):
    config = h3_adaln_config(residual, branch, gate, row_map, weight, modulation,
                             gate_slot, shift_slot, scale_slot, eps)
    spec = _contracts.h3_adaln(config, quantize, torch.bfloat16, torch.int8, torch.float32)
    return dispatch(
        spec, uint_buffers=("row_map",),
        residual=ensure_mps_contiguous(residual.to(torch.bfloat16), "residual"),
        branch=ensure_mps_contiguous(branch.to(torch.bfloat16), "branch"),
        gate_modulation=ensure_mps_contiguous(gate.to(torch.bfloat16), "gate_modulation"),
        row_map=ensure_mps_contiguous(row_map.to(torch.int32), "row_map"),
        weight=ensure_mps_contiguous(weight.to(torch.bfloat16), "weight"),
        norm_modulation=ensure_mps_contiguous(modulation.to(torch.bfloat16), "norm_modulation"),
        eps=scalar_f32(eps),
    )


def h3_gate_adaln_bf16(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate_modulation: torch.Tensor,
    row_map: torch.Tensor,
    weight: torch.Tensor,
    norm_modulation: torch.Tensor,
    *,
    gate_slot: int = 2,
    shift_slot: int = 3,
    scale_slot: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 residual gate + SIMD RMSNorm + AdaLN modulation on PyTorch MPS.

    Uses ``kernels/gpu/h3_gate_adaln_bf16_exact_simd.metal``.
    The row map must contain valid zero-based condition indices.
    """
    return _h3_adaln(residual, branch, gate_modulation, row_map, weight, norm_modulation,
                     gate_slot, shift_slot, scale_slot, eps, quantize=False)


def h3_gate_adaln_quantize_int8(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate_modulation: torch.Tensor,
    row_map: torch.Tensor,
    weight: torch.Tensor,
    norm_modulation: torch.Tensor,
    *,
    gate_slot: int = 2,
    shift_slot: int = 3,
    scale_slot: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused BF16 residual gate + SIMD RMSNorm + AdaLN + dynamic INT8 quantizer on PyTorch MPS.

    Uses ``kernels/gpu/h3_gate_adaln_quantize_int8.metal``.
    The row map must contain valid zero-based condition indices.
    """
    return _h3_adaln(residual, branch, gate_modulation, row_map, weight, norm_modulation,
                     gate_slot, shift_slot, scale_slot, eps, quantize=True)


def gdn_fused_prep(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    q_scale: Optional[float] = None,
    k_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Gated-DeltaNet operand prep (conv + SiLU + Q/K/V split + L2 norm) on PyTorch MPS.

    Uses ``kernels/gpu/gdn_fused_prep.metal``.
    """
    check_gdn_prep(x, weight, num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps, q_scale, k_scale)
    spec = _contracts.gdn_fused_prep(x.shape, weight.shape[1], num_k_heads, num_v_heads,
                                      head_k_dim, head_v_dim, eps, q_scale, k_scale, x.dtype)
    return dispatch(spec, x=ensure_mps_contiguous(x, "x"),
                    weight=ensure_mps_contiguous(weight, "weight"), length=x.shape[-2])


def causal_depthwise_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D convolution over ``[1, L, C]`` on PyTorch MPS.

    Uses ``kernels/gpu/causal_depthwise_conv.metal``.
    """
    check_causal_conv(x, weight)
    if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        weight = weight.to(torch.float32)
    _, length, channels = x.shape
    spec = _contracts.causal_depthwise_conv(length, channels, x.dtype)
    out, = dispatch(spec, x=ensure_mps_contiguous(x, "x"),
                    weight=ensure_mps_contiguous(weight, "weight"), length=length, kernel_size=weight.shape[1])
    return out


def attn_res(
    b0: torch.Tensor,
    b1: torch.Tensor,
    p: torch.Tensor,
    query: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Fused two-phase softmax attention-residual mix on PyTorch MPS.

    Uses ``kernels/gpu/attn_res.metal``.
    """
    check_attn_res((b0, b1, p), query)
    spec = _contracts.attn_res(b0.shape, 2, query.shape[0], False, torch.float32)
    out, = dispatch(
        spec, b0=ensure_mps_contiguous(b0.to(torch.float32), "b0"),
        b1=ensure_mps_contiguous(b1.to(torch.float32), "b1"),
        p=ensure_mps_contiguous(p.to(torch.float32), "p"),
        query=ensure_mps_contiguous(query.to(torch.float32), "query"), scale=scalar_f32(scale),
    )
    return out


def moe_swiglu_scaled(
    y: torch.Tensor,
    *,
    gate_cap: float = 7.0,
    up_cap: float = 7.0,
    expert_indices: Optional[torch.Tensor] = None,
    global_scales: Optional[torch.Tensor] = None,
    post_scale: float = 1.0,
) -> torch.Tensor:
    """Fused softcapped scaled MoE SwiGLU on PyTorch MPS.

    Uses ``kernels/gpu/moe_swiglu_scaled.metal``.
    """
    has_s = check_moe_swiglu_scaled(y, expert_indices, global_scales)
    spec = _contracts.moe_swiglu_scaled(y.shape, y.dtype, has_s, vectorize=False)
    if has_s:
        idx = ensure_mps_contiguous(expert_indices.to(torch.int32), "expert_indices")
        gs = ensure_mps_contiguous(global_scales.to(torch.float32), "global_scales")
    else:
        idx, gs = scalar_i32(0), scalar_f32(1.0)
    act, = dispatch(
        spec, uint_buffers=("idx",),
        y=ensure_mps_contiguous(y, "y"), idx=idx, gs=gs, c=scalar_f32(post_scale),
        gcap=scalar_f32(gate_cap), ucap=scalar_f32(up_cap),
    )
    return act


def sample_gumbel(
    logits: torch.Tensor,
    seed: int,
    base_pos: int = 0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Deterministic GPU SplitMix64 Gumbel-Max sampling on PyTorch MPS.

    Uses ``kernels/gpu/sample_gumbel_p1.metal`` + ``kernels/gpu/argmax_p2.metal``.
    """
    check_sampling(logits, temperature)
    squeeze = logits.ndim == 1
    l2 = logits.reshape(1, -1) if squeeze else logits
    rows, vocab = l2.shape
    if l2.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        l2 = l2.to(torch.float32)
    l_in = ensure_mps_contiguous(l2, "logits")
    first, reduce = _contracts.sample_gumbel(rows, vocab, torch.float32, torch.int32,
                                              preamble=read_include("limits.h") + "\n")

    def _to_i32(u: int) -> int:
        return u - 0x100000000 if u >= 0x80000000 else u

    meta = torch.tensor([_to_i32(v & 0xFFFFFFFF) for v in (seed, seed >> 32, base_pos)],
                        dtype=torch.int32, device="mps")
    pv, pi = dispatch(first, uint_buffers=("meta_u", "pi"), x=l_in, meta_u=meta, inv_t=scalar_f32(1.0 / temperature))
    out, = dispatch(reduce, uint_buffers=("pi", "out"), pv=pv, pi=pi)
    return out.reshape(()) if squeeze else out
