"""Drop-in MLX Metal kernel wrappers backed by MetalInfer's MSL library."""

from __future__ import annotations

import math
import struct
from typing import Optional

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source, read_include

_ARGMAX_TG = 256
_ARGMAX_CH = 2048
_TOPKP_CAP = 512
_TOPKP_TG = 256


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def gumbel_noise_f32(seed: int, pos: int, token: int) -> float:
    """Deterministic SplitMix64 Gumbel(0, 1) noise matching ``et_gumbel`` in MSL."""
    mask = 0xFFFFFFFFFFFFFFFF
    x = (
        (seed & mask)
        ^ (((pos & 0xFFFFFFFF) * 0x9E3779B97F4A7C15) & mask)
        ^ (((token & 0xFFFFFFFF) * 0xBF58476D1CE4E5B9) & mask)
    )
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    x = (x ^ (x >> 31)) & mask
    u = _f32(_f32(float((x >> 40) & 0x00FFFFFF) + 0.5) * _f32(1.0 / 16777216.0))
    return _f32(-math.log(-math.log(u)))


def gemv_params(n_out: int, k: int) -> tuple[int, int, int, int, int, int]:
    """Geometry tuple ``(bm, bn, sm, sn, tm, tn)`` matching ``exact_gemv.rs``."""
    tm, tn, sm, sn, bn = 4, 4, 1, 32, 1
    bm = 8 if n_out >= 4096 else 4
    if k <= 64:
        bm, sm, sn = 1, 8, 4
    elif k >= 16 * n_out:
        bm, bn = 1, 8
    if n_out < tm:
        tm = 1
    return bm, bn, sm, sn, tm, tn


def packed_residual_rmsnorm(
    x: mx.array,
    delta: mx.array,
    weight: mx.array,
    eps: float = 1e-5,
    *,
    auto_fallback: bool = True,
) -> tuple[mx.array, mx.array]:
    """Fused residual add ``(x + delta)`` and RMSNorm in a single Metal launch.

    Returns ``(residual, normalized)`` with the same shape as ``x``.
    Uses the fused width-2048 BF16 kernel when inputs match; otherwise falls
    back to stock MLX ops when ``auto_fallback=True``.
    """
    is_fast = (
        x.dtype == mx.bfloat16
        and delta.dtype == mx.bfloat16
        and weight.dtype == mx.bfloat16
        and x.size == 2048
        and delta.size == 2048
        and weight.size == 2048
    )
    if not is_fast:
        if not auto_fallback:
            raise ValueError(
                "packed_residual_rmsnorm requires BF16 tensors of 2048 elements"
            )
        res = x + delta
        return res, mx.fast.rms_norm(res, weight, eps)

    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    src = read_gpu_source("packed_residual_rmsnorm.metal").replace(
        "EPSILON", f"{float(eps):.12e}f"
    )
    kernel = compile_kernel(
        name=f"metalinfer_packed_residual_rmsnorm_{eps_bits:08x}",
        input_names=("x", "delta", "weight"),
        output_names=("packed",),
        source=src,
        header="#pragma clang fp contract(off)\n",
    )
    packed = kernel(
        inputs=[x, delta, weight],
        template=[("T", mx.bfloat16)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(4096,)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return packed[:2048].reshape(x.shape), packed[2048:].reshape(x.shape)


def multirow_gemv(
    w: mx.array,
    x: mx.array,
    *,
    auto_fallback: bool = True,
    widen: bool = False,
) -> mx.array:
    """Decode-bit-exact multi-row GEMV computing ``x @ w.T`` for small ``R`` (1..16).

    Args:
        w: Weight matrix ``[N, K]``.
        x: Activations ``[R, K]`` (or ``[K]``).
        auto_fallback: Use matmul above 16 rows. Disable for exact verification.
        widen: With FP32 weights, widen BF16 or FP16 activations in the kernel.
    """
    squeeze = x.ndim == 1
    x2 = x.reshape(1, -1) if squeeze else x
    rows, k = int(x2.shape[0]), int(x2.shape[1])
    if rows > 16 or int(w.shape[1]) != k:
        if auto_fallback and int(w.shape[1]) == k:
            out = x2 @ w.T
            return out[0] if squeeze else out
        raise ValueError(f"multirow_gemv expects R<=16 and matching K, got w={w.shape}, x={x.shape}")

    in_kernel = widen and w.dtype == mx.float32 and x2.dtype in (mx.bfloat16, mx.float16)
    if x2.dtype != w.dtype and not in_kernel:
        x2 = x2.astype(w.dtype)
    out = _launch_multirow_gemv(w, x2, router16=False)
    return out[0] if squeeze else out


def multirow_gemv_router16(weights: mx.array, inputs: mx.array) -> mx.array:
    """Project small batches with BF16 router weights and FP32 accumulation and output."""
    if (weights.ndim != 2 or weights.dtype != mx.bfloat16 or inputs.ndim != 2
            or inputs.shape[1] != weights.shape[1] or not 1 <= inputs.shape[0] <= 16
            or min(weights.shape) < 1 or not mx.issubdtype(inputs.dtype, mx.floating)):
        raise ValueError("router16 expects BF16 [N, K] weights and floating [1..16, K] inputs")
    return _launch_multirow_gemv(weights, inputs, router16=True)


def _launch_multirow_gemv(weights: mx.array, inputs: mx.array, *, router16: bool) -> mx.array:
    n_out, width = weights.shape
    rows = inputs.shape[0]
    bm, bn, sm, sn, tm, tn = gemv_params(n_out, width)
    dtype = mx.float32 if router16 else weights.dtype
    if router16:
        tm = 1
    per_tgp = bm * sm * tm
    threads = 32 * bn * bm
    n_tgp = (n_out + per_tgp - 1) // per_tgp

    kernel = compile_kernel(
        name="metalinfer_multirow_gemv_router16" if router16 else "metalinfer_multirow_gemv",
        input_names=("mat", "vec"),
        output_names=("out",),
        source=read_gpu_source("multirow_gemv_router16.metal" if router16 else "multirow_gemv_bf16.metal"),
    )
    return kernel(
        inputs=[weights, inputs],
        template=[
            ("T", dtype),
            ("R", rows),
            ("IN", width),
            ("OUT", n_out),
            ("BM", bm),
            ("BN", bn),
            ("SM", sm),
            ("SN", sn),
            ("TM", tm),
            ("TN", tn),
        ],
        grid=(n_tgp * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, n_out)],
        output_dtypes=[dtype],
    )[0]


def wide_gemv(weights: mx.array, inputs: mx.array, sgs: int = 4, rps: int = 1) -> mx.array:
    """Project one to sixteen BF16 vectors with the wide GEMV reduction order."""
    outputs, width = weights.shape
    vectors, input_width = inputs.shape
    if (not outputs or not width or width % 4 or input_width != width or not 1 <= vectors <= 16
            or weights.dtype != mx.bfloat16 or inputs.dtype != mx.bfloat16):
        raise ValueError("wide_gemv expects BF16 [N, K] and [1..16, K] with K divisible by four")
    if not 1 <= sgs <= 32 or not 1 <= rps <= 4:
        raise ValueError("wide_gemv requires 1..32 SIMD groups and 1..4 rows per group")
    groups = (outputs + sgs * rps - 1) // (sgs * rps)
    kernel = compile_kernel("metalinfer_wide_gemv", ("mat", "xv"), ("out",), read_gpu_source("wide_gemv.metal"))
    return kernel(
        inputs=[weights, inputs],
        template=[("T", weights.dtype), ("V", vectors), ("K", width), ("N", outputs), ("SGS", sgs), ("RPS", rps)],
        grid=(groups * 32 * sgs, 1, 1), threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(vectors, outputs)], output_dtypes=[weights.dtype],
    )[0]


def multirow_gemv_qkv3(
    w: mx.array,
    x3: mx.array,
    c0: int,
    c1: int,
    c2: int,
    *,
    auto_fallback: bool = True,
) -> mx.array:
    """3-way routed sliding-attention ``in_proj`` GEMV in a single launch.

    Routes output rows ``[0, c0)``, ``[c0, c1)``, ``[c1, c2)`` to input slices
    ``x3[0]``, ``x3[1]``, ``x3[2]`` respectively (``w: [OUT, K]``, ``x3: [3, R, K]``).
    """
    rows, k = int(x3.shape[1]), int(x3.shape[2])
    n_out = int(w.shape[0])
    bm, bn, sm, sn, tm, tn = gemv_params(n_out, k)
    can_fuse = (
        int(x3.shape[0]) == 3
        and int(w.shape[1]) == k
        and rows <= 16
        and c0 % tm == 0
        and c1 % tm == 0
        and c2 % tm == 0
    )
    if not can_fuse:
        if not auto_fallback:
            raise ValueError(
                f"multirow_gemv_qkv3 contract failed: w={w.shape}, x3={x3.shape}, splits=({c0},{c1},{c2}), tm={tm}"
            )
        return mx.concatenate(
            [x3[0] @ w[:c0].T, x3[1] @ w[c0:c1].T, x3[2] @ w[c1:c2].T], axis=-1
        )

    xin = x3 if x3.dtype == w.dtype else x3.astype(w.dtype)
    per_tgp = bm * sm * tm
    threads = 32 * bn * bm
    n_tgp = (n_out + per_tgp - 1) // per_tgp
    kernel = compile_kernel(
        name="metalinfer_multirow_gemv_qkv3",
        input_names=("mat", "vec"),
        output_names=("out",),
        source=read_gpu_source("multirow_gemv_qkv3.metal"),
    )
    return kernel(
        inputs=[w, xin],
        template=[
            ("T", w.dtype),
            ("R", rows),
            ("IN", k),
            ("OUT", n_out),
            ("C0", c0),
            ("C1", c1),
            ("C2", c2),
            ("BM", bm),
            ("BN", bn),
            ("SM", sm),
            ("SN", sn),
            ("TM", tm),
            ("TN", tn),
        ],
        grid=(n_tgp * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, n_out)],
        output_dtypes=[w.dtype],
    )[0]


def route_topk(logits: mx.array, bias: mx.array, top_k: int, route_scale: float):
    """Select experts by sigmoid score plus bias; normalize the unbiased scores."""
    rows, experts = logits.shape
    if not rows or bias.size != experts or not 1 <= top_k <= experts:
        raise ValueError("expected one bias per expert and 1 <= top_k <= expert count")
    if mx.default_device() != mx.gpu or experts % 32:
        scores = mx.sigmoid(logits)
        indices = mx.argpartition(-(scores + bias.reshape(-1)), kth=top_k - 1, axis=-1)[..., :top_k]
        selected = mx.take_along_axis(scores, indices, axis=-1)
        return indices, selected / (mx.sum(selected, axis=-1, keepdims=True) + 1e-20) * route_scale
    kernel = compile_kernel(
        "metalinfer_route_topk", ("logits", "bias", "route_scale"), ("inds", "weights"),
        read_gpu_source("router_source.metal"),
    )
    indices, weights = kernel(
        inputs=[logits.astype(mx.float32), bias.astype(mx.float32), mx.array([route_scale], dtype=mx.float32)],
        template=[("E", experts), ("K", top_k)], grid=(rows * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)], output_dtypes=[mx.uint32, mx.float32],
    )
    return indices, weights


def moe_slot_plan_m4(
    expert_indices: mx.array,
    num_experts: int,
    slot_cap: Optional[int] = None,
) -> tuple[mx.array, int]:
    """Pack MoE routing pairs sharing the same expert into M=4 slots on GPU.

    Args:
        expert_indices: ``[R, top_k]`` or flat ``[NP]`` integer expert IDs.
        num_experts: Total experts ``E`` (``<= 128``).
        slot_cap: Maximum number of slots to allocate (defaults to ``NP``).

    Returns:
        ``(plan, slot_cap)`` where ``plan`` has shape ``[slot_cap, 5]`` U32.
    """
    idx = expert_indices.reshape(-1)
    if idx.dtype != mx.uint32:
        idx = idx.astype(mx.uint32)
    n_pairs = int(idx.size)
    s_cap = int(slot_cap) if slot_cap is not None else n_pairs
    if num_experts > 128:
        raise ValueError(f"moe_slot_plan_m4 supports num_experts <= 128, got {num_experts}")

    kernel = compile_kernel(
        name="metalinfer_moe_slot_plan_m4",
        input_names=("idx",),
        output_names=("plan",),
        source=read_gpu_source("moe_slot_plan_m4.metal"),
    )
    plan = kernel(
        inputs=[idx],
        template=[
            ("E", num_experts),
            ("NP", n_pairs),
            ("NPMAX", n_pairs),
            ("SCAP", s_cap),
        ],
        grid=(num_experts, 1, 1),
        threadgroup=(num_experts, 1, 1),
        output_shapes=[(s_cap, 5)],
        output_dtypes=[mx.uint32],
    )[0]
    return plan, s_cap


def moe_slot_m4_qmv(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    expert_indices: mx.array,
    num_experts: int,
    top_k: int,
    *,
    bits: int = 4,
    group_size: int = 16,
    plan: Optional[mx.array] = None,
    slot_cap: Optional[int] = None,
) -> mx.array:
    """Vectorized M=4 shared-weight quantized MoE QMV (FP4/FP8).

    Drop-in replacement for ``mx.gather_qmm(..., mode="nvfp4" | "mxfp4" | "mxfp8")``
    when multiple speculative/batch tokens hit the same experts.

    Args:
        x: ``[R, K]`` (shared across top_k, ``XPER=1``) or ``[R, top_k, K]`` /
            ``[R*top_k, K]`` (pair-major, ``XPER=top_k``).
        w: ``[E, OUT, K_packed]`` U32 quantized weights.
        scales: ``[E, OUT, K // group_size]`` U8 scales.
        expert_indices: ``[R, top_k]`` expert IDs.
    Returns:
        ``[R, top_k, 1, OUT]`` matching ``mx.gather_qmm`` output shape.
    """
    rows = int(expert_indices.shape[0])
    n_out = int(w.shape[1])
    k = int(w.shape[2]) * 32 // bits
    if x.ndim == 2 and int(x.shape[0]) == rows:
        x_flat = x
        x_per = 1
    elif x.ndim == 3 and int(x.shape[0]) == rows and int(x.shape[1]) == top_k:
        x_flat = x.reshape(rows * top_k, k)
        x_per = top_k
    elif x.ndim == 2 and int(x.shape[0]) == rows * top_k:
        x_flat = x
        x_per = top_k
    else:
        raise ValueError(f"Unsupported x shape {x.shape} for rows={rows}, top_k={top_k}, K={k}")

    if plan is None:
        plan, s_cap = moe_slot_plan_m4(expert_indices, num_experts, slot_cap)
    else:
        s_cap = int(plan.shape[0])

    block = 32 * (32 // bits) * 2
    fast = (n_out % 8 == 0) and (k % block == 0)
    tiles = n_out // 8

    kernel = compile_kernel(
        name="metalinfer_moe_slot_m4_qmv",
        input_names=("w", "scales", "x", "plan"),
        output_names=("y",),
        source=read_gpu_source("moe_slot_m4_qmv.metal"),
        header=read_include("moe_slot_m4_lut.h"),
    )
    y = kernel(
        inputs=[w, scales, x_flat, plan],
        template=[
            ("T", x_flat.dtype),
            ("BITS", bits),
            ("GS", group_size),
            ("IN", k),
            ("OUT", n_out),
            ("TOPK", top_k),
            ("XPER", x_per),
            ("SCAP", s_cap),
            ("FAST", fast),
        ],
        grid=(32, 4 * tiles * s_cap, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows * top_k, n_out)],
        output_dtypes=[x_flat.dtype],
    )[0]
    return y.reshape(rows, top_k, 1, n_out)


def moe_slot_m4_qmv_swiglu(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    expert_indices: mx.array,
    num_experts: int,
    top_k: int,
    *,
    bits: int = 4,
    group_size: int = 16,
    gate_cap: float = 10.0,
    up_cap: float = 10.0,
    expert_scales: Optional[mx.array] = None,
    scale_const: float = 1.0,
    plan: Optional[mx.array] = None,
    slot_cap: Optional[int] = None,
) -> mx.array:
    """Fused M=4 shared-weight MoE gate+up QMV with exact capped SwiGLU epilogue.

    Returns pair-major activations ``[R * top_k, OUT // 2]``.
    """
    rows = int(expert_indices.shape[0])
    n_out = int(w.shape[1])
    k = int(w.shape[2]) * 32 // bits
    if plan is None:
        plan, s_cap = moe_slot_plan_m4(expert_indices, num_experts, slot_cap)
    else:
        s_cap = int(plan.shape[0])

    block = 32 * (32 // bits) * 2
    fast = (n_out % 8 == 0) and (k % block == 0)
    tiles = n_out // 8
    has_s = expert_scales is not None
    gcap_a = mx.array([gate_cap], dtype=mx.float32)
    ucap_a = mx.array([up_cap], dtype=mx.float32)
    gs_a = expert_scales.astype(mx.float32) if expert_scales is not None else gcap_a
    c_a = mx.array([scale_const], dtype=mx.float32)

    kernel = compile_kernel(
        name="metalinfer_moe_slot_m4_qmv_swiglu",
        input_names=("w", "scales", "x", "plan", "gs", "c", "gcap", "ucap"),
        output_names=("act",),
        source=read_gpu_source("moe_slot_m4_qmv_swiglu.metal"),
        header=read_include("moe_slot_m4_lut.h"),
    )
    return kernel(
        inputs=[w, scales, x, plan, gs_a, c_a, gcap_a, ucap_a],
        template=[
            ("T", x.dtype),
            ("BITS", bits),
            ("GS", group_size),
            ("IN", k),
            ("OUT", n_out),
            ("TOPK", top_k),
            ("XPER", 1),
            ("SCAP", s_cap),
            ("FAST", fast),
            ("HAS_S", has_s),
        ],
        grid=(32, 4 * tiles * s_cap, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows * top_k, n_out // 2)],
        output_dtypes=[x.dtype],
    )[0]


def flash_banded_attention(
    queries: mx.array, keys: mx.array, values: mx.array, rel: mx.array, sink: mx.array,
    *, scale: float, window: int = 0, left_padding: Optional[mx.array] = None,
) -> mx.array:
    """Causal BF16 prefill with grouped heads, backward relative bias and a per-query sink."""
    batch, heads, length, width = queries.shape
    key_batch, kv_heads, context, key_width = keys.shape
    if (min(queries.shape) < 1 or key_batch != batch or not kv_heads or heads % kv_heads
            or context < length or values.shape != keys.shape or width != key_width
            or width % 8 or width > 128 or window < 0):
        raise ValueError("expected matching grouped Q/K/V, context >= queries and head width divisible by 8 up to 128")
    if (queries.dtype != mx.bfloat16 or keys.dtype != queries.dtype or values.dtype != queries.dtype
            or rel.dtype != queries.dtype or rel.ndim != 4 or not rel.size
            or rel.shape[:3] != (batch, length, heads) or sink.shape != (batch, length, heads)):
        raise ValueError("expected BF16 Q/K/V and bias [B, L, H, R], with sinks [B, L, H]")
    if left_padding is None:
        left_padding = mx.zeros((batch,), dtype=mx.int32)
    elif left_padding.shape != (batch,):
        raise ValueError("expected one left padding length per batch element")
    dims = mx.concatenate([mx.array([length, context], dtype=mx.int32), left_padding.astype(mx.int32)])
    kernel = compile_kernel(
        "metalinfer_flash_banded", ("q", "k", "v", "rel", "sink", "dims", "scale"), ("out",),
        read_gpu_source("flash_source.metal"), ensure_row_contiguous=False,
    )
    output = kernel(
        inputs=[queries, keys, values, mx.contiguous(rel), mx.contiguous(sink.astype(mx.float32)),
                dims, mx.array([scale], dtype=mx.float32)],
        template=[("T", queries.dtype), ("D", width), ("HQ", heads), ("HKV", kv_heads),
                  ("R", rel.shape[-1]), ("WINDOW", int(window))],
        grid=(((length + 31) // 32) * 128, heads, batch), threadgroup=(128, 1, 1),
        output_shapes=[(batch, length, heads, width)], output_dtypes=[queries.dtype],
    )[0]
    return output.transpose(0, 2, 1, 3)


def xattn_verify(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sinks: mx.array,
    scale: float,
    base: int,
    *,
    window: int = 0,
    blocks: int = 32,
) -> mx.array:
    """Split-KV multi-row banded / sliding-window verify attention with sinks.

    Args:
        q: ``[1, Hq, L, D]``
        k, v: ``[1, Hkv, S, D]``
        rel: ``[1, L, Hq, R]`` relative bias band
        sinks: ``[1, L, Hq]`` per-query attention sinks
        scale: Softmax scale (e.g. ``D ** -0.5``)
        base: Number of prefix tokens preceding row 0 (so row ``r`` attends to ``base + r + 1`` keys)
    Returns:
        ``[1, Hq, L, D]``
    """
    _, hq, length, d = (int(x) for x in q.shape)
    hkv = int(k.shape[1])
    r = int(rel.shape[3])
    gqa = hq // hkv
    if 32 * gqa * length > 1024:
        raise ValueError(f"xattn_verify requires 32 * GQA * L <= 1024, got GQA={gqa}, L={length}")

    p1 = compile_kernel(
        name="metalinfer_xattn_pass1_rows",
        input_names=("q", "k", "v", "rel", "sinks", "scale", "dims"),
        output_names=("partials", "sums", "maxs"),
        source=read_gpu_source("xattn_pass1_rows.metal"),
        ensure_row_contiguous=False,
    )
    p2 = compile_kernel(
        name="metalinfer_xattn_pass2",
        input_names=("partials", "sums", "maxs"),
        output_names=("out",),
        source=read_gpu_source("xattn_pass2.metal"),
    )
    scale_a = mx.array([scale], dtype=mx.float32)
    dims_a = mx.array([base], dtype=mx.int32)
    partials, sums, maxs = p1(
        inputs=[q, k, v, rel, sinks, scale_a, dims_a],
        template=[
            ("T", q.dtype),
            ("D", d),
            ("HQ", hq),
            ("GQA", gqa),
            ("L", length),
            ("R", r),
            ("WINDOW", window),
            ("BLOCKS", blocks),
        ],
        grid=(32 * hkv, gqa * length, blocks),
        threadgroup=(32, gqa * length, 1),
        output_shapes=[(hq * length, blocks, d), (hq * length, blocks), (hq * length, blocks)],
        # partials and maxs carry dtype T (BF16); sums is F32. maxs is not
        # F32, which would misalign pass 2's `const device T* mp` load.
        output_dtypes=[q.dtype, mx.float32, q.dtype],
    )
    out = p2(
        inputs=[partials, sums, maxs],
        template=[("T", q.dtype), ("D", d), ("BLOCKS", blocks)],
        grid=(hq * length * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(hq * length, d)],
        output_dtypes=[q.dtype],
    )[0]
    return out.reshape(1, hq, length, d)


def sample_gumbel(
    logits: mx.array,
    seed: int,
    base_pos: int = 0,
    temperature: float = 1.0,
) -> mx.array:
    """Zero-sync GPU SplitMix64 Gumbel-Max sampling for multi-row ``logits`` ``[R, V]``.

    Returns ``[R]`` ``int32`` token IDs lazily on GPU.
    """
    squeeze = logits.ndim == 1
    l2 = logits.reshape(1, -1) if squeeze else logits
    if l2.dtype != mx.float32:
        l2 = l2.astype(mx.float32)
    rows, vocab = int(l2.shape[0]), int(l2.shape[1])
    nc = (vocab + _ARGMAX_CH - 1) // _ARGMAX_CH

    meta_u = mx.array([seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, base_pos & 0xFFFFFFFF], dtype=mx.uint32)
    inv_t = mx.array([1.0 / float(temperature)], dtype=mx.float32)
    hdr = read_include("gumbel_splitmix64.h")

    p1 = compile_kernel(
        name="metalinfer_sample_gumbel_p1",
        input_names=("x", "meta_u", "inv_t"),
        output_names=("pv", "pi"),
        source=read_gpu_source("sample_gumbel_p1.metal"),
        header=hdr,
    )
    p2 = compile_kernel(
        name="metalinfer_argmax_p2",
        input_names=("pv", "pi"),
        output_names=("out",),
        source=read_gpu_source("argmax_p2.metal"),
        header=hdr,
    )
    pv, pi = p1(
        inputs=[l2, meta_u, inv_t],
        template=[("N", vocab), ("NC", nc), ("CH", _ARGMAX_CH), ("TG", _ARGMAX_TG)],
        grid=(nc * _ARGMAX_TG, rows, 1),
        threadgroup=(_ARGMAX_TG, 1, 1),
        output_shapes=[(rows, nc), (rows, nc)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    out = p2(
        inputs=[pv, pi],
        template=[("NC", nc), ("TG", _ARGMAX_TG)],
        grid=(_ARGMAX_TG, rows, 1),
        threadgroup=(_ARGMAX_TG, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.uint32],
    )[0].astype(mx.int32)
    return out[0] if squeeze else out


def sample_topkp(
    logits: mx.array,
    seed: int,
    base_pos: int = 0,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
) -> list[int]:
    """Exact deterministic SplitMix64 Gumbel-Max sampling with ``top_k`` / ``top_p``.

    Uses 2-pass GPU sparse nucleus compaction (``v >= max - 14 * T``) with exact
    full-row fallback when sparse probability mass falls below ``top_p``.
    """
    l2 = logits.reshape(1, -1) if logits.ndim == 1 else logits
    if top_k is None and top_p >= 1.0:
        toks = sample_gumbel(l2, seed=seed, base_pos=base_pos, temperature=temperature)
        mx.eval(toks)
        return [int(v) for v in toks.tolist()]

    if l2.dtype != mx.float32:
        l2 = l2.astype(mx.float32)
    rows, vocab = int(l2.shape[0]), int(l2.shape[1])
    inv_temp = _f32(1.0 / float(temperature))
    params_f = mx.array([inv_temp, 14.0 * float(temperature)], dtype=mx.float32)

    k_stats = compile_kernel(
        name="metalinfer_sample_topkp_stats",
        input_names=("x", "params_f"),
        output_names=("stats",),
        source=read_gpu_source("sample_topkp_stats.metal"),
    )
    k_col = compile_kernel(
        name="metalinfer_sample_topkp_collect",
        input_names=("x", "stats", "params_f"),
        output_names=("counts", "c_ids", "c_vals"),
        source=read_gpu_source("sample_topkp_collect.metal"),
        atomic_outputs=True,
    )
    stats = k_stats(
        inputs=[l2, params_f],
        template=[("N", vocab), ("TG", _TOPKP_TG)],
        grid=(_TOPKP_TG, rows, 1),
        threadgroup=(_TOPKP_TG, 1, 1),
        output_shapes=[(rows * 2,)],
        output_dtypes=[mx.float32],
    )[0]
    counts, c_ids, c_vals = k_col(
        inputs=[l2, stats, params_f],
        template=[("N", vocab), ("CAP", _TOPKP_CAP)],
        grid=(((vocab + _TOPKP_TG - 1) // _TOPKP_TG) * _TOPKP_TG, rows, 1),
        threadgroup=(_TOPKP_TG, 1, 1),
        output_shapes=[(rows,), (rows, _TOPKP_CAP), (rows, _TOPKP_CAP)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
        init_value=0.0,
    )
    mx.eval(stats, counts, c_ids, c_vals)
    stats_h = stats.tolist()
    counts_h = counts.tolist()
    ids_h = c_ids.tolist()
    vals_h = c_vals.tolist()

    full_host: Optional[list[list[float]]] = None
    out: list[int] = []
    for r in range(rows):
        gm = float(stats_h[r * 2])
        tot = float(stats_h[r * 2 + 1])
        cnt = int(counts_h[r])
        pos = base_pos + r
        used_sparse = 0 < cnt <= _TOPKP_CAP
        if used_sparse:
            cands = [
                (
                    int(ids_h[r][j]),
                    struct.unpack("<f", struct.pack("<I", int(vals_h[r][j])))[0],
                )
                for j in range(cnt)
            ]
        else:
            if full_host is None:
                full_host = l2.tolist()
            cands = [(i, v) for i, v in enumerate(full_host[r]) if math.isfinite(v)]
        if not cands:
            out.append(0)
            continue
        cands.sort(key=lambda item: (-item[1], item[0]))
        if top_k is not None and len(cands) > top_k:
            cands = cands[:top_k]
        if top_p < 1.0 and tot > 0.0:
            cum = 0.0
            keep = 1
            for i, (_, z) in enumerate(cands):
                cum += math.exp((z - gm) * inv_temp) / tot
                keep = i + 1
                if cum >= top_p:
                    break
            if used_sparse and cum < top_p and (top_k is None or len(cands) < top_k):
                if full_host is None:
                    full_host = l2.tolist()
                cands = [(i, v) for i, v in enumerate(full_host[r]) if math.isfinite(v)]
                cands.sort(key=lambda item: (-item[1], item[0]))
                if top_k is not None and len(cands) > top_k:
                    cands = cands[:top_k]
                cum = 0.0
                keep = 1
                for i, (_, z) in enumerate(cands):
                    cum += math.exp((z - gm) * inv_temp) / tot
                    keep = i + 1
                    if cum >= top_p:
                        break
            cands = cands[:keep]
        best_sc = float("-inf")
        best_tok = cands[0][0]
        for tok, z in cands:
            sc = _f32(_f32(z) * inv_temp + gumbel_noise_f32(seed, pos, tok))
            if sc > best_sc or (sc == best_sc and tok < best_tok):
                best_sc = sc
                best_tok = tok
        out.append(int(best_tok))
    return out


def accept_len(target: mx.array, props: mx.array) -> mx.array:
    """GPU-side speculative acceptance prefix length ``a in 0..=K`` (returns ``[1]`` I32)."""
    t = target.reshape(-1)
    p = props.reshape(-1)
    if t.dtype != mx.int32:
        t = t.astype(mx.int32)
    if p.dtype != mx.int32:
        p = p.astype(mx.int32)
    k = min(int(t.size), int(p.size))
    kernel = compile_kernel(
        name="metalinfer_accept_len",
        input_names=("target", "props"),
        output_names=("out",),
        source=read_gpu_source("accept_len.metal"),
    )
    return kernel(
        inputs=[t, p],
        template=[("K", k)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def causal_depthwise_conv(x: mx.array, weight: mx.array) -> mx.array:
    """Causal depthwise 1D convolution over ``[1, L, C]`` with zero history.

    Uses ``kernels/gpu/causal_depthwise_conv.metal`` with FP32 tap accumulation.
    ``weight`` has shape ``[C, K]`` (cast to float32).
    """
    if x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(f"causal_depthwise_conv expects x shape [1, L, C], got {x.shape}")
    if weight.ndim != 2 or weight.shape[0] != x.shape[2]:
        raise ValueError(
            f"causal_depthwise_conv expects weight shape [C, K] matching C={x.shape[2]}, got {weight.shape}"
        )
    _, length, channels = x.shape
    kernel_size = weight.shape[1]
    w_f32 = weight if weight.dtype == mx.float32 else weight.astype(mx.float32)
    l_arr = mx.array(length, dtype=mx.int32)
    k_arr = mx.array(kernel_size, dtype=mx.int32)
    time_tg = 1
    while time_tg * 2 <= 32 and time_tg * 2 <= length:
        time_tg *= 2
    chan_tg = min(1024 // time_tg, channels)
    kernel = compile_kernel(
        "metalinfer_causal_depthwise_conv",
        ("x", "weight", "length", "kernel_size"),
        ("out",),
        read_gpu_source("causal_depthwise_conv.metal"),
    )
    return kernel(
        inputs=[x, w_f32, l_arr, k_arr],
        template=[("InT", x.dtype), ("C", channels)],
        grid=(channels, length, 1),
        threadgroup=(chan_tg, time_tg, 1),
        output_shapes=[(1, length, channels)],
        output_dtypes=[x.dtype],
    )[0]


def gdn_fused_prep(
    x: mx.array,
    weight: mx.array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    q_scale: Optional[float] = None,
    k_scale: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused Gated-DeltaNet operand chain: causal depthwise conv + SiLU + Q/K/V split + Q/K L2 norm.

    Uses ``kernels/gpu/gdn_fused_prep.metal``.
    ``x`` has shape ``[1, T, C]`` or ``[T, C]`` where ``C = 2 * Hk * Dk + Hv * Dv``.
    ``weight`` has shape ``[C, S]``.
    Returns ``(q, k, v)`` with shapes ``([T, Hk, Dk], [T, Hk, Dk], [T, Hv, Dv])``
    (or leading batch dim ``1`` if ``x`` was 3D).
    """
    squeeze = x.ndim == 2
    x2 = x if squeeze else x.reshape(x.shape[1], x.shape[2])
    length, channels = x2.shape
    expected_c = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    if channels != expected_c:
        raise ValueError(f"gdn_fused_prep expects C={expected_c}, got {channels}")
    if head_k_dim % 32 != 0 or head_v_dim % 32 != 0:
        raise ValueError("gdn_fused_prep requires head_k_dim and head_v_dim divisible by 32")
    if num_v_heads % num_k_heads != 0:
        raise ValueError("gdn_fused_prep requires num_v_heads divisible by num_k_heads")
    s_taps = weight.shape[1]
    qs = (head_k_dim ** -0.5) if q_scale is None else q_scale
    header = (
        f"constant constexpr float EPSILON = {eps:.9e}f;\n"
        f"constant constexpr float QSCALE = {qs:.9e}f;\n"
        f"constant constexpr float KSCALE = {k_scale:.9e}f;\n"
    )
    kernel = compile_kernel(
        f"metalinfer_gdn_fused_prep_{eps:.3e}_{qs:.6e}_{k_scale:.6e}".replace(".", "_").replace("-", "m").replace("+", "p"),
        ("x", "weight", "length"),
        ("q", "k", "v"),
        read_gpu_source("gdn_fused_prep.metal"),
        header=header,
    )
    tt = 4
    grid_y = ((length + tt - 1) // tt) * tt
    l_arr = mx.array(length, dtype=mx.int32)
    q, k, v = kernel(
        inputs=[x2, weight, l_arr],
        template=[
            ("InT", x2.dtype),
            ("C", channels),
            ("S", s_taps),
            ("Hk", num_k_heads),
            ("Hv", num_v_heads),
            ("Dk", head_k_dim),
            ("Dv", head_v_dim),
        ],
        grid=(32, grid_y, num_v_heads),
        threadgroup=(32, tt, 1),
        output_shapes=[
            (length, num_k_heads, head_k_dim),
            (length, num_k_heads, head_k_dim),
            (length, num_v_heads, head_v_dim),
        ],
        output_dtypes=[x2.dtype, x2.dtype, x2.dtype],
    )
    if not squeeze:
        q = q.reshape(1, length, num_k_heads, head_k_dim)
        k = k.reshape(1, length, num_k_heads, head_k_dim)
        v = v.reshape(1, length, num_v_heads, head_v_dim)
    return q, k, v


def interleaved_qk_norm_rope(
    q: mx.array,
    k: mx.array,
    wq: mx.array,
    wk: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    *,
    num_heads: int,
    head_dim: int,
) -> tuple[mx.array, mx.array]:
    """Fused Q/K RMSNorm + interleaved-pair RoPE + head-major layout transpose.

    Uses ``kernels/gpu/interleaved_qk_norm_rope.metal``.
    ``q`` and ``k`` have shape ``[B, L, H * D]`` (or ``[B, L, H, D]`` reshaped to 3D).
    ``wq``, ``wk`` have shape ``[D]``; ``cos_t``, ``sin_t`` have shape ``[L, D // 2]``.
    Returns ``(out_q, out_k)`` with shape ``[B, H, L, D]``.
    """
    q3 = q.reshape(q.shape[0], q.shape[1], num_heads * head_dim) if q.ndim == 4 else q
    k3 = k.reshape(k.shape[0], k.shape[1], num_heads * head_dim) if k.ndim == 4 else k
    b, l, hd = q3.shape
    if hd != num_heads * head_dim:
        raise ValueError(f"expected last dim {num_heads * head_dim}, got {hd}")
    nrows = b * l * num_heads
    kernel = compile_kernel(
        "metalinfer_interleaved_qk_norm_rope",
        ("q", "k", "wq", "wk", "cos_t", "sin_t"),
        ("out_q", "out_k"),
        read_gpu_source("interleaved_qk_norm_rope.metal"),
        ensure_row_contiguous=False,
    )
    out_q, out_k = kernel(
        inputs=[q3, k3, wq, wk, cos_t, sin_t],
        template=[
            ("TQ", q3.dtype),
            ("TK", k3.dtype),
            ("B", b),
            ("L", l),
            ("H", num_heads),
            ("D", head_dim),
        ],
        grid=(nrows * 32, 1, 1),
        threadgroup=(min(256, nrows * 32), 1, 1),
        output_shapes=[(b, num_heads, l, head_dim), (b, num_heads, l, head_dim)],
        output_dtypes=[q3.dtype, k3.dtype],
    )
    return out_q, out_k


_NO_CONTRACTION = "#pragma clang fp contract(off)\n"


def prefill_gate_out(attention: mx.array, gate: mx.array) -> mx.array:
    """Read strided [B, heads, L, D] attention and apply the [B, L, heads*D] sigmoid gate."""
    batch, heads, length, width = attention.shape
    channels = heads * width
    if min(attention.shape) < 1 or gate.shape != (batch, length, channels):
        raise ValueError("prefill_gate_out expects matching attention and gate dimensions")
    kernel = compile_kernel(
        "metalinfer_prefill_gate_out", ("attn", "gate"), ("out",),
        read_gpu_source("prefill_gate_out.metal"), header=_NO_CONTRACTION, ensure_row_contiguous=False,
    )
    return kernel(
        inputs=[attention, gate], template=[("C", channels), ("HD", width), ("T", gate.dtype)],
        grid=(channels, batch * length, 1), threadgroup=(min(256, channels), 1, 1),
        output_shapes=[gate.shape], output_dtypes=[gate.dtype],
    )[0]


def prefill_residual_out(residual: mx.array, update: mx.array, dtype: mx.Dtype) -> mx.array:
    """Add the update to an FP32 residual and cast once to the requested dtype."""
    if residual.dtype != mx.float32 or not residual.size or residual.shape != update.shape:
        raise ValueError("prefill_residual_out expects an FP32 residual and a matching update")
    kernel = compile_kernel(
        "metalinfer_prefill_residual_out", ("res", "m"), ("out",),
        read_gpu_source("prefill_residual_out.metal"), header=_NO_CONTRACTION,
    )
    return kernel(
        inputs=[residual, update], template=[("N", residual.size), ("T", dtype)],
        grid=(residual.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[residual.shape], output_dtypes=[dtype],
    )[0]


def rms_norm_fused(inputs: mx.array, weight: Optional[mx.array], eps: float,
                   out_dtype: mx.Dtype, compute_dtype: Optional[mx.Dtype] = None) -> mx.array:
    """Normalize the last axis, preserving the compute, weight and output rounding order."""
    width = inputs.shape[-1]
    if not width or (weight is not None and weight.shape != (width,)):
        raise ValueError("RMSNorm requires a nonempty last axis and an optional matching weight vector")
    if (mx.default_device() != mx.gpu or not inputs.size or width > 4096
            or not mx.issubdtype(inputs.dtype, mx.floating)):
        values = inputs.astype(compute_dtype) if compute_dtype is not None else inputs
        return mx.fast.rms_norm(values, weight, eps).astype(out_dtype)
    if compute_dtype is None:
        compute_dtype = inputs.dtype
    if weight is not None and compute_dtype != weight.dtype:
        compute_dtype = mx.float32
    threads = 32 * ((width + 127) // 128)
    epsilon = mx.array([eps], dtype=mx.float32)
    kernel = compile_kernel("metalinfer_rms_fused", ("x", "w", "eps"), ("out",), read_gpu_source("rms_fused.metal"))
    return kernel(
        inputs=[inputs, weight if weight is not None else epsilon, epsilon],
        template=[("TX", inputs.dtype), ("TC", compute_dtype), ("TO", out_dtype), ("D", width),
                  ("HAS_W", weight is not None)],
        grid=((inputs.size // width) * threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[inputs.shape], output_dtypes=[out_dtype],
    )[0]


def prefill_residual_rms(
    h: mx.array,
    a: mx.array,
    eps: float = 1e-6,
    *,
    boundary: bool = False,
) -> tuple[mx.array, mx.array]:
    """Fused prefill residual add ``(h + a)`` and unscaled RMSNorm in one launch.

    Uses ``kernels/gpu/prefill_residual_rms.metal``.
    Returns ``(res, nrm)`` in float32 with the same shape as ``a``.
    """
    orig_shape = a.shape
    d = orig_shape[-1]
    rows = a.size // d
    if d > 4096:
        raise ValueError(f"prefill_residual_rms supports D <= 4096, got {d}")
    h2 = h.reshape(rows, d)
    a2 = a.reshape(rows, d)
    eps_arr = mx.array([eps], dtype=mx.float32)
    tg = min(1024, (((d + 3) // 4 + 31) // 32) * 32)
    kernel = compile_kernel(
        "metalinfer_prefill_residual_rms",
        ("h", "a", "eps"),
        ("res", "nrm"),
        read_gpu_source("prefill_residual_rms.metal"),
    )
    res, nrm = kernel(
        inputs=[h2, a2, eps_arr],
        template=[("D", d), ("BOUNDARY", boundary)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, d), (rows, d)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return res.reshape(orig_shape), nrm.reshape(orig_shape)


def _scalar_f32(value: float | mx.array) -> mx.array:
    if isinstance(value, mx.array):
        return value.reshape(1).astype(mx.float32)
    return mx.array([value], dtype=mx.float32)


def moe_combine_sorted(
    outputs: mx.array, inverse: mx.array, weights: mx.array, scales: Optional[mx.array] = None,
) -> mx.array:
    """Undo expert sorting with a valid inverse permutation and reduce in route order."""
    if inverse.size != weights.size or (scales is not None and scales.size != weights.size):
        raise ValueError("expected one inverse index and optional scale per route")
    arguments = [inverse.astype(mx.uint32), weights.astype(mx.float32),
                 (weights if scales is None else scales).astype(mx.float32)]
    return _moe_combine(outputs, weights.shape, "sorted", ("inv", "weights", "s2"), arguments, scales is not None)


def moe_combine_rows(
    outputs: mx.array, weights: mx.array, indices: mx.array,
    global_scales: Optional[mx.array] = None, post_scale: Optional[mx.array] = None,
) -> mx.array:
    """Reduce row-ordered expert outputs, optionally gathering scales by valid expert index."""
    scaled = global_scales is not None
    if (indices.size != weights.size or scaled != (post_scale is not None)
            or (scaled and (not global_scales.size or post_scale.size != 1))):
        raise ValueError("expected one index per route and both or neither scale inputs")
    arguments = [weights.astype(mx.float32), indices.reshape(-1).astype(mx.uint32),
                 global_scales if scaled else weights, post_scale if scaled else weights]
    return _moe_combine(outputs, weights.shape, "rows", ("weights", "inds", "gs", "c"), arguments, scaled)


def _moe_combine(outputs, shape, layout, names, arguments, scaled):
    rows, top_k = shape
    width = outputs.shape[-1]
    if (not rows or not 1 <= top_k <= 32 or not width or width % 4
            or outputs.size != rows * top_k * width or outputs.dtype not in (mx.float16, mx.bfloat16)):
        raise ValueError("expected one FP16/BF16 vector per route, width divisible by 4 and top_k in 1..32")
    kernel = compile_kernel(
        f"metalinfer_moe_combine_{layout}", ("z", *names), ("out",),
        read_gpu_source(f"moe_combine_{layout}.metal"), header=_NO_CONTRACTION,
    )
    return kernel(
        inputs=[outputs.reshape(rows * top_k, width), *arguments],
        template=[("T", outputs.dtype), ("HD", width), ("TOPK", top_k), ("VEC", 4), ("HAS_S2", scaled)],
        grid=(width // 4, rows, 1), threadgroup=(min(256, width // 4), 1, 1),
        output_shapes=[(rows, width)], output_dtypes=[outputs.dtype],
    )[0]


def moe_swiglu_scaled(
    y: mx.array,
    *,
    gate_cap: float | mx.array = 7.0,
    up_cap: float | mx.array = 7.0,
    expert_indices: Optional[mx.array] = None,
    global_scales: Optional[mx.array] = None,
    post_scale: float | mx.array = 1.0,
) -> mx.array:
    """Fused softcapped MoE SwiGLU with optional per-expert NVFP4 post-scaling.

    Uses ``kernels/gpu/moe_swiglu_scaled.metal``.
    ``y`` has interleaved gate/up pairs of shape ``[..., 2 * I]``.
    Returns ``[..., I]`` of the same dtype as ``y``.
    """
    if y.ndim < 2 or min(y.shape) == 0 or y.shape[-1] % 2 != 0:
        raise ValueError(f"moe_swiglu_scaled expects shape [..., 2*I], got {y.shape}")
    two_i = y.shape[-1]
    pairs = y.size // two_i
    i_dim = two_i // 2
    if (expert_indices is None) != (global_scales is None):
        raise ValueError("expert_indices and global_scales must be supplied together")
    has_s = expert_indices is not None
    if has_s and (expert_indices.size != pairs or not global_scales.size):
        raise ValueError("expected one expert index per row and nonempty global_scales")
    idx = expert_indices.astype(mx.uint32) if has_s else mx.zeros((1,), dtype=mx.uint32)
    gs = global_scales.astype(mx.float32) if has_s else mx.ones((1,), dtype=mx.float32)
    c_arr = _scalar_f32(post_scale)
    gcap_arr = _scalar_f32(gate_cap)
    ucap_arr = _scalar_f32(up_cap)
    vectorized = pairs >= 64 and i_dim % 4 == 0 and y.dtype in (mx.bfloat16, mx.float16)
    lanes = 4 if vectorized else 1
    threads = i_dim // lanes
    group = 144 if vectorized and threads % 144 == 0 else min(threads, 256)
    kernel = compile_kernel(
        f"metalinfer_moe_swiglu_scaled_{lanes}",
        ("y", "idx", "gs", "c", "gcap", "ucap"),
        ("act",),
        read_gpu_source("moe_swiglu_scaled.metal"),
        header=f"#pragma clang fp contract(off)\n#define MI_SWIGLU_PAIRS {lanes}\n",
    )
    return kernel(
        inputs=[y, idx, gs, c_arr, gcap_arr, ucap_arr],
        template=[("T", y.dtype), ("I", i_dim), ("HAS_S", has_s)],
        grid=(threads, pairs, 1),
        threadgroup=(group, 1, 1),
        output_shapes=[(*y.shape[:-1], i_dim)],
        output_dtypes=[y.dtype],
    )[0]


def l2_clip_fused(
    x: mx.array,
    scale: mx.array,
    threshold: float | mx.array,
    tau: Optional[mx.array] = None,
) -> mx.array:
    """Fused scale + L2-norm clip + optional per-token ``tau`` attention epilogue.

    Uses ``kernels/gpu/l2_clip_fused.metal``.
    ``x`` has shape ``[B, L, H, D]`` with D a multiple of four. ``scale`` is
    scalar or ``[H, D]``. ``threshold`` is a number or a single MLX value.
    ``tau``, when present, contains one value per sequence position.
    """
    if x.ndim != 4:
        raise ValueError(f"l2_clip_fused expects 4D [B, L, H, D], got {x.shape}")
    batch, length, heads, width = x.shape
    if min(x.shape) == 0 or width % 4:
        raise ValueError("l2_clip_fused requires nonempty dimensions and D divisible by 4")
    scale_full = scale.size != 1
    if scale_full and scale.shape != (heads, width):
        raise ValueError(f"expected a scalar or [{heads}, {width}] scale, got {scale.shape}")
    if tau is not None and tau.size != length:
        raise ValueError(f"expected {length} tau values, got {tau.size}")
    nrows = batch * length * heads
    d_is_simd = width == 128
    has_tau = tau is not None
    thr_arr = _scalar_f32(threshold)
    tau_arr = mx.contiguous(tau.reshape(-1).astype(mx.float32)) if has_tau else thr_arr
    kernel = compile_kernel(
        "metalinfer_l2_clip_fused",
        ("x", "scale", "threshold", "tau"),
        ("out",),
        read_gpu_source("l2_clip_fused.metal"),
        ensure_row_contiguous=False,
    )
    if d_is_simd:
        grid = (nrows * 32, 1, 1)
        tg = (min(256, nrows * 32), 1, 1)
    else:
        grid = (nrows, 1, 1)
        tg = (min(256, nrows), 1, 1)
    return kernel(
        inputs=[x, mx.contiguous(scale.reshape(-1)), thr_arr, tau_arr],
        template=[
            ("T", x.dtype),
            ("D", width),
            ("D_IS_SIMD", d_is_simd),
            ("HEADS", heads),
            ("NROWS", nrows),
            ("LROWS", length),
            ("HAS_TAU", has_tau),
            ("SCALE_FULL", scale_full),
        ],
        grid=grid,
        threadgroup=tg,
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def attn_res(
    b0: mx.array,
    b1: mx.array,
    p: mx.array,
    query: mx.array,
    scale: float,
) -> mx.array:
    """Fused two-phase softmax attention-residual mix over 3 residual streams.

    Uses ``kernels/gpu/attn_res.metal``.
    ``b0``, ``b1``, ``p`` have shape ``[R, H]`` (float32); ``query`` has shape ``[Q, H]`` (float32).
    Returns ``[R, Q, H]`` (float32).
    """
    return attn_res_streams((b0, b1, p), query, scale)


def attn_res_mix(blocks, partial: mx.array, query: mx.array, scale: float, *, regs: bool = True) -> mx.array:
    """Mix completed residual blocks and a partial sum, preserving batch and sequence axes."""
    return attn_res_streams((*blocks, partial), query, scale, regs=regs)


def attn_res_streams(
    streams: tuple[mx.array, ...], query: mx.array, scale: float, *, regs: bool = True,
) -> mx.array:
    """Mix two to five [rows, hidden] or [batch, length, hidden] streams, partial sum last."""
    if not 2 <= len(streams) <= 5:
        raise ValueError("attn_res expects two to five residual streams")
    shape = streams[0].shape
    if len(shape) not in (2, 3) or min(shape) == 0 or any(source.shape != shape for source in streams):
        raise ValueError("attn_res requires matching nonempty 2D or 3D streams")
    hidden = shape[-1]
    rows = streams[0].size // hidden
    if query.ndim != 2 or not query.shape[0] or query.shape[1] != hidden:
        raise ValueError(f"attn_res expects nonempty queries with width {hidden}")
    blocks = len(streams) - 1
    q_cnt = query.shape[0]
    tg = 256
    cached = regs and rows <= 8 and hidden == 2304 and q_cnt <= 4
    header = f"#define MI_ATTN_BLOCKS {blocks}\n"
    if cached:
        header += "#define MI_ATTN_CACHE 1\n"
    s_arr = mx.array([scale], dtype=mx.float32)
    kernel = compile_kernel(
        f"metalinfer_attn_res_{blocks}_{int(cached)}",
        (*[f"b{index}" for index in range(blocks)], "p", "query", "scale"),
        ("out",),
        read_gpu_source("attn_res.metal"),
        header=header,
    )
    return kernel(
        inputs=[
            *[source.astype(mx.float32) for source in streams],
            query.astype(mx.float32),
            s_arr,
        ],
        template=[("Q", q_cnt), ("H", hidden), ("TG", tg)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(*shape[:-1], q_cnt, hidden)],
        output_dtypes=[mx.float32],
    )[0]


def h3_gate_adaln_bf16(
    residual: mx.array,
    branch: mx.array,
    gate_modulation: mx.array,
    row_map: mx.array,
    weight: mx.array,
    norm_modulation: mx.array,
    *,
    gate_slot: int = 2,
    shift_slot: int = 3,
    scale_slot: int = 4,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Fused MiniMax-H3 BF16 residual gate + exact 256-way SIMD RMSNorm + AdaLN modulation.

    Uses ``kernels/gpu/h3_gate_adaln_bf16_exact_simd.metal``.
    Returns ``(gated_residual, output)`` with shape ``[ROWS, WIDTH]`` in bfloat16.
    """
    if residual.ndim != 2 or branch.shape != residual.shape:
        raise ValueError(f"residual/branch shape mismatch: {residual.shape} vs {branch.shape}")
    rows, width = residual.shape
    slots = gate_modulation.shape[1]
    if width > 5376:
        raise ValueError(f"h3_gate_adaln_bf16 supports width <= 5376, got {width}")
    eps_arr = mx.array([eps], dtype=mx.float32)
    rmap = row_map.astype(mx.uint32)
    kernel = compile_kernel(
        "metalinfer_h3_gate_adaln_bf16_exact_simd",
        ("residual", "branch", "gate_modulation", "row_map", "weight", "norm_modulation", "eps"),
        ("gated_residual", "output"),
        read_gpu_source("h3_gate_adaln_bf16_exact_simd.metal"),
    )
    gr, out = kernel(
        inputs=[
            residual.astype(mx.bfloat16),
            branch.astype(mx.bfloat16),
            gate_modulation.astype(mx.bfloat16),
            rmap,
            weight.astype(mx.bfloat16),
            norm_modulation.astype(mx.bfloat16),
            eps_arr,
        ],
        template=[
            ("ROWS", rows),
            ("WIDTH", width),
            ("SLOTS", slots),
            ("GATE_SLOT", gate_slot),
            ("SHIFT_SLOT", shift_slot),
            ("SCALE_SLOT", scale_slot),
        ],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width), (rows, width)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return gr, out


def h3_qkv_rope_bf16(
    qkv: mx.array,
    q_weight: mx.array,
    k_weight: mx.array,
    rope_cos: mx.array,
    rope_sin: mx.array,
    *,
    num_heads: int,
    grouped: bool = False,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused MiniMax-H3 cooperative BF16 QKV split + Q/K RMSNorm + split-half RoPE (D=128).

    Uses ``kernels/gpu/h3_qkv_rope_bf16_coop.metal``.
    ``qkv`` has shape ``[SEQ, 3 * HEADS * 128]``.
    ``rope_cos``, ``rope_sin`` have shape ``[SEQ, ROPE_HALF]`` (bfloat16).
    Returns ``(query, key, value)`` with shape ``[SEQ, HEADS, 128]`` in bfloat16.
    """
    if qkv.ndim != 2 or qkv.shape[1] != 3 * num_heads * 128:
        raise ValueError(f"expected qkv shape [SEQ, {3 * num_heads * 128}], got {qkv.shape}")
    seq = qkv.shape[0]
    rope_half = rope_cos.shape[1]
    eps_arr = mx.array([eps], dtype=mx.float32)
    head_groups = (num_heads + 3) // 4
    kernel = compile_kernel(
        "metalinfer_h3_qkv_rope_bf16_coop",
        ("qkv", "q_weight", "k_weight", "rope_cos", "rope_sin", "eps"),
        ("query", "key", "value"),
        read_gpu_source("h3_qkv_rope_bf16_coop.metal"),
    )
    q, k, v = kernel(
        inputs=[
            qkv.astype(mx.bfloat16),
            q_weight.astype(mx.bfloat16),
            k_weight.astype(mx.bfloat16),
            rope_cos.astype(mx.bfloat16),
            rope_sin.astype(mx.bfloat16),
            eps_arr,
        ],
        template=[
            ("SEQ", seq),
            ("HEADS", num_heads),
            ("ROPE_HALF", rope_half),
            ("GROUPED", grouped),
        ],
        grid=(head_groups * 128, seq, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(seq, num_heads, 128), (seq, num_heads, 128), (seq, num_heads, 128)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return q, k, v

def layer_norm_modulate_4096(x: mx.array, mod: mx.array) -> mx.array:
    """Fused non-affine LayerNorm (width=4096, eps=1e-6) + AdaLN scale modulation ``(1 + mod)``.

    Uses ``kernels/gpu/layer_norm_modulate_4096.metal``.
    ``x`` must be row-contiguous ``[1, T, 4096]`` in bfloat16; ``mod`` is ``[1, T, >=4096]`` (may be strided/broadcast).
    """
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 4096:
        raise ValueError(f"layer_norm_modulate_4096 expects x shape [1, T, 4096], got {x.shape}")
    t = x.shape[1]
    kernel = compile_kernel(
        "metalinfer_layer_norm_modulate_4096",
        ("x", "mod"),
        ("out",),
        read_gpu_source("layer_norm_modulate_4096.metal"),
        ensure_row_contiguous=False,
    )
    return kernel(
        inputs=[mx.contiguous(x.astype(mx.bfloat16)), mod.astype(mx.bfloat16)],
        grid=(256, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, t, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]


def gated_residual_layer_norm_modulate_4096(
    x: mx.array,
    a: mx.array,
    gate_mod: mx.array,
    mod: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fused tanh-gated residual + LayerNorm-4096 + AdaLN scale modulation.

    Uses ``kernels/gpu/gated_residual_layer_norm_modulate_4096.metal``.
    Computes ``x1 = x + tanh(gate_mod[:, :, 4096:]) * a`` and ``out = LayerNorm(x1) * (1 + mod[:, :, :4096])``.
    Returns ``(x1, out)`` of shape ``[1, T, 4096]`` in bfloat16.
    """
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 4096 or a.shape != x.shape:
        raise ValueError(f"expected x/a shape [1, T, 4096], got {x.shape} and {a.shape}")
    t = x.shape[1]
    kernel = compile_kernel(
        "metalinfer_gated_residual_layer_norm_modulate_4096",
        ("x", "a", "gate_mod", "mod"),
        ("x1", "out"),
        read_gpu_source("gated_residual_layer_norm_modulate_4096.metal"),
        ensure_row_contiguous=False,
    )
    x1, out = kernel(
        inputs=[
            mx.contiguous(x.astype(mx.bfloat16)),
            mx.contiguous(a.astype(mx.bfloat16)),
            gate_mod.astype(mx.bfloat16),
            mod.astype(mx.bfloat16),
        ],
        grid=(256, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, t, 4096), (1, t, 4096)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return x1, out


def h3_quantize_bf16_int8_rows(x: mx.array) -> tuple[mx.array, mx.array]:
    """Dynamic per-row symmetric BF16 -> INT8 quantizer with SIMD max-abs reduction.

    Uses ``kernels/gpu/h3_quantize_bf16_int8_rows.metal``.
    Returns ``(quantized [ROWS, WIDTH] int8, scales [ROWS] float32)``.
    """
    if x.ndim != 2:
        raise ValueError(f"h3_quantize_bf16_int8_rows expects 2D [ROWS, WIDTH], got {x.shape}")
    rows, width = x.shape
    kernel = compile_kernel(
        "metalinfer_h3_quantize_bf16_int8_rows",
        ("input",),
        ("output", "scales"),
        read_gpu_source("h3_quantize_bf16_int8_rows.metal"),
    )
    q, s = kernel(
        inputs=[x.astype(mx.bfloat16)],
        template=[("ROWS", rows), ("WIDTH", width)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width), (rows,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


def h3_gate_adaln_quantize_int8(
    residual: mx.array,
    branch: mx.array,
    gate_modulation: mx.array,
    row_map: mx.array,
    weight: mx.array,
    norm_modulation: mx.array,
    *,
    gate_slot: int = 2,
    shift_slot: int = 3,
    scale_slot: int = 4,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused BF16 residual gate + SIMD RMSNorm + AdaLN + dynamic per-row INT8 quantizer.

    Uses ``kernels/gpu/h3_gate_adaln_quantize_int8.metal``.
    Returns ``(gated_residual [ROWS, WIDTH] bf16, quantized [ROWS, WIDTH] int8, scales [ROWS] f32)``.
    """
    if residual.ndim != 2 or branch.shape != residual.shape:
        raise ValueError(f"residual/branch shape mismatch: {residual.shape} vs {branch.shape}")
    rows, width = residual.shape
    slots = gate_modulation.shape[1]
    if width > 5376:
        raise ValueError(f"h3_gate_adaln_quantize_int8 supports width <= 5376, got {width}")
    eps_arr = mx.array([eps], dtype=mx.float32)
    rmap = row_map.astype(mx.uint32)
    kernel = compile_kernel(
        "metalinfer_h3_gate_adaln_quantize_int8",
        ("residual", "branch", "gate_modulation", "row_map", "weight", "norm_modulation", "eps"),
        ("gated_residual", "quantized", "quantized_scales"),
        read_gpu_source("h3_gate_adaln_quantize_int8.metal"),
    )
    gr, q, s = kernel(
        inputs=[
            residual.astype(mx.bfloat16),
            branch.astype(mx.bfloat16),
            gate_modulation.astype(mx.bfloat16),
            rmap,
            weight.astype(mx.bfloat16),
            norm_modulation.astype(mx.bfloat16),
            eps_arr,
        ],
        template=[
            ("ROWS", rows),
            ("WIDTH", width),
            ("SLOTS", slots),
            ("GATE_SLOT", gate_slot),
            ("SHIFT_SLOT", shift_slot),
            ("SCALE_SLOT", scale_slot),
        ],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width), (rows, width), (rows,)],
        output_dtypes=[mx.bfloat16, mx.int8, mx.float32],
    )
    return gr, q, s


def paged_attention_decode(
    query: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    block_tables: mx.array,
    context_lens: mx.array,
    *,
    scale: Optional[float] = None,
) -> mx.array:
    """8-SIMD-group online-softmax GQA PagedAttention decode (read-only KV cache).

    Uses ``kernels/gpu/paged_attention_decode.metal``.
    ``query``: ``[BATCH, HQ, HEAD_DIM]`` (BF16/F16/F32).
    ``k_cache``, ``v_cache``: ``[NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM]``.
    ``block_tables``: ``[BATCH, MAX_BLOCKS_PER_SEQ]`` int32.
    ``context_lens``: ``[BATCH]`` int32.
    """
    if query.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError(f"invalid shapes: query={query.shape}, k_cache={k_cache.shape}, v_cache={v_cache.shape}")
    batch, hq, head_dim = query.shape
    _, block_size, hkv, d_kv = k_cache.shape
    if d_kv != head_dim or head_dim % 32 != 0 or hq % hkv != 0:
        raise ValueError(f"incompatible heads/dim: HQ={hq}, HKV={hkv}, D={head_dim}")
    max_blocks = block_tables.shape[1]
    sc = (head_dim ** -0.5) if scale is None else scale
    scale_arr = mx.array([sc], dtype=mx.float32)
    kernel = compile_kernel(
        "metalinfer_paged_attention_decode",
        ("query", "k_cache", "v_cache", "block_tables", "context_lens", "scale"),
        ("out",),
        read_gpu_source("paged_attention_decode.metal"),
    )
    return kernel(
        inputs=[
            query,
            k_cache,
            v_cache,
            block_tables.astype(mx.int32),
            context_lens.astype(mx.int32),
            scale_arr,
        ],
        template=[
            ("T", query.dtype),
            ("HQ", hq),
            ("HKV", hkv),
            ("HEAD_DIM", head_dim),
            ("BLOCK_SIZE", block_size),
            ("MAX_BLOCKS_PER_SEQ", max_blocks),
        ],
        grid=(256 * hq, batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, hq, head_dim)],
        output_dtypes=[query.dtype],
    )[0]
