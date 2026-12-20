"""Drop-in MLX Metal kernel wrappers backed by MetalInfer's MSL library."""

from __future__ import annotations

import struct
from functools import lru_cache
from typing import Optional

import mlx.core as mx

from . import _contracts, _projections, device
from ._projections import gemv_params
from ._greedy import GreedyHead
from ._sampling import gumbel_noise_f32, sample_gumbel, sample_topkp, sample_topkp_gpu
from ._lossless import LosslessBF16
from ._hybrid import hyper_add_read, hyper_read, moe_combine_shared, moe_router_sigmoid_topk, moe_router_softmax_topk
from ._rope import project_qk_norm_rope, split_qk_norm_rope
from ._qsa import qsa_block_mask, qsa_decode_scores, qsa_gated_attention, qsa_indexer_scores, qsa_prep_qk
from ._moe import (bf16_swiglu_down, block_fp8_swiglu_down, moe_m4_swiglu_down,
                   moe_slot_m4_qmv, moe_slot_m4_qmv_swiglu, moe_slot_plan_m4)
from ._gdn import gated_delta_prefill, gdn_decode_step, gdn_fused_prep, gdn_input_gemv, gdn_output, gdn_prefill_inputs
from ._validation import (check_attn_res, check_causal_conv, check_h3_qkv, check_moe_swiglu_scaled,
                          check_paged_decode, h3_adaln_config)
from ._loader import compile_kernel, dispatch, read_gpu_source, read_include


@lru_cache(maxsize=32)
def _packed_rms_kernel(eps: float):
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    src = read_gpu_source("packed_residual_rmsnorm.metal").replace(
        "EPSILON", f"{float(eps):.12e}f"
    )
    return compile_kernel(
        name=f"metalinfer_packed_residual_rmsnorm_{eps_bits:08x}",
        input_names=("x", "delta", "weight"),
        output_names=("packed", "normalized"),
        source=src,
        header="#pragma clang fp contract(off)\n#define MI_SPLIT_RMS_OUTPUTS\n",
    )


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
        and x.size == 2048 and x.shape[-1] == 2048
        and delta.shape == x.shape
        and weight.shape == (2048,)
    )
    if not is_fast:
        if not auto_fallback:
            raise ValueError(
                "packed_residual_rmsnorm requires BF16 tensors of 2048 elements"
            )
        res = x + delta
        return res, mx.fast.rms_norm(res, weight, eps)

    residual, normalized = _packed_rms_kernel(float(eps))(
        inputs=[x, delta, weight],
        template=[("T", mx.bfloat16)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, x.shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return residual, normalized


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
    if (w.ndim != 2 or x.ndim not in (1, 2) or x.shape[-1] != w.shape[1]
            or min(w.shape) < 1 or min(x.shape) < 1):
        raise ValueError(f"multirow_gemv expects [N, K] and [K] or [R, K], got {w.shape}, {x.shape}")
    squeeze = x.ndim == 1
    x2 = x[None] if squeeze else x
    in_kernel = widen and w.dtype == mx.float32 and x2.dtype in (mx.bfloat16, mx.float16)
    if x2.shape[0] > 16:
        if not auto_fallback:
            raise ValueError("multirow_gemv expects R<=16 with auto_fallback=False")
        return x2 @ w.T
    if x2.dtype != w.dtype and not in_kernel:
        x2 = x2.astype(w.dtype)
    spec = _projections.multirow_gemv(x2.shape[0], w.shape[1], w.shape[0], w.dtype)
    out, = dispatch(spec, mat=w, vec=x2)
    return out[0] if squeeze else out


def multirow_gemv_router16(weights: mx.array, inputs: mx.array) -> mx.array:
    """Project small batches with BF16 router weights and FP32 accumulation and output."""
    if (weights.ndim != 2 or weights.dtype != mx.bfloat16 or inputs.ndim != 2
            or inputs.shape[1] != weights.shape[1] or not 1 <= inputs.shape[0] <= 16
            or min(weights.shape) < 1 or not mx.issubdtype(inputs.dtype, mx.floating)):
        raise ValueError("router16 expects BF16 [N, K] weights and floating [1..16, K] inputs")
    spec = _projections.multirow_gemv(inputs.shape[0], weights.shape[1], weights.shape[0],
                                      mx.float32, router16=True)
    return dispatch(spec, mat=weights, vec=inputs)[0]


def swiglu_gemv(gate: mx.array, up: mx.array, x: mx.array) -> mx.array:
    """Compute SiLU(x @ gate.T) * (x @ up.T) for BF16 decode rows.

    The separate [out, in] weights share a single read of each input tile.
    The input can have arbitrary leading dimensions and a final dimension
    divisible by 128. Both projections round to BF16 before activation.
    """
    if (gate.ndim != 2 or up.shape != gate.shape or not x.ndim or not x.size
            or not gate.shape[0] or gate.shape[1] != x.shape[-1] or x.shape[-1] % 128):
        raise ValueError("expected two [out, in] weights and an input of width in divisible by 128")
    if not gate.dtype == up.dtype == x.dtype == mx.bfloat16:
        raise ValueError("swiglu_gemv requires BF16 weights and inputs")
    n, k = gate.shape
    spec = _projections.swiglu_gemv(x.shape, n, x.dtype, _projections.swiglu_tm(n, k))
    return dispatch(spec, gate=gate, up=up, x=x)[0]


def mpp_swiglu_gemm(gate: mx.array, up: mx.array, x: mx.array) -> mx.array:
    """Metal 4 BF16 prefill projection with fused SwiGLU, all sizes multiples of 64."""
    if gate.ndim != 2 or gate.shape != up.shape or not x.ndim or x.shape[-1] != gate.shape[1]:
        raise ValueError("expected gate and up [N, K] with matching input [..., K]")
    n, k = gate.shape
    if not gate.dtype == up.dtype == x.dtype == mx.bfloat16:
        raise ValueError("expected BF16 input and projection weights")
    bm, bn, bk, _ = _projections.MPP_TILE
    if min(n, k, x.size) <= 0 or n % bn or k % bk or (x.size // k) % bm:
        raise ValueError("expected positive M, N and K divisible by 64")
    return _mpp_swiglu_gemm(gate, up, x, _projections.swiglu_stripe(x.size // k, n, k))


def _mpp_swiglu_gemm(gate, up, x, stripe):
    spec = _projections.mpp_swiglu_gemm(x.shape, gate.shape[0], x.dtype, stripe)
    return dispatch(spec, gate=gate, up=up, x=x)[0]


def wide_gemv(weights: mx.array, inputs: mx.array, sgs: int = 4, rps: int = 1) -> mx.array:
    """Project one to sixteen BF16 vectors with the wide GEMV reduction order."""
    outputs, width = weights.shape
    vectors, input_width = inputs.shape
    if (not outputs or not width or width % 4 or input_width != width or not 1 <= vectors <= 16
            or weights.dtype != mx.bfloat16 or inputs.dtype != mx.bfloat16):
        raise ValueError("wide_gemv expects BF16 [N, K] and [1..16, K] with K divisible by four")
    if not 1 <= sgs <= 32 or not 1 <= rps <= 4:
        raise ValueError("wide_gemv requires 1..32 SIMD groups and 1..4 rows per group")
    spec = _projections.wide_gemv(vectors, width, outputs, weights.dtype, sgs, rps)
    return dispatch(spec, mat=weights, xv=inputs)[0]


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
    Any trailing rows from ``c2`` to ``OUT`` use the first slice.
    """
    if (w.ndim != 2 or x3.ndim != 3 or x3.shape[0] != 3
            or min(x3.shape) < 1 or x3.shape[2] != w.shape[1] or not w.shape[0]
            or not all(isinstance(c, int) for c in (c0, c1, c2))
            or not 0 <= c0 <= c1 <= c2 <= w.shape[0]):
        raise ValueError(f"invalid QKV dimensions or splits: {w.shape}, {x3.shape}, {(c0, c1, c2)}")
    _, rows, k = x3.shape
    n_out = w.shape[0]
    if rows > 16:
        if not auto_fallback:
            raise ValueError("multirow_gemv_qkv3 expects R<=16 with auto_fallback=False")
        segments = ((0, 0, c0), (1, c0, c1), (2, c1, c2), (0, c2, n_out))
        return mx.concatenate([x3[i] @ w[start:end].T for i, start, end in segments
                               if end > start], axis=-1)

    spec = _projections.multirow_gemv(rows, k, n_out, w.dtype, cuts=(c0, c1, c2))
    return dispatch(spec, mat=w, vec=x3.astype(w.dtype))[0]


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
    ``weight`` has shape ``[C, K]``. FP16 and BF16 taps are promoted in registers.
    """
    check_causal_conv(x, weight)
    if weight.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        weight = weight.astype(mx.float32)
    _, length, channels = x.shape
    spec = _contracts.causal_depthwise_conv(length, channels, x.dtype)
    out, = dispatch(spec, x=x, weight=weight, length=mx.array(length, dtype=mx.int32),
                    kernel_size=mx.array(weight.shape[1], dtype=mx.int32))
    return out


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
    if not a.ndim or not a.size:
        raise ValueError("prefill_residual_rms requires nonempty tensors")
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
    has_s = check_moe_swiglu_scaled(y, expert_indices, global_scales)
    idx = expert_indices.astype(mx.uint32) if has_s else mx.zeros((1,), dtype=mx.uint32)
    gs = global_scales.astype(mx.float32) if has_s else mx.ones((1,), dtype=mx.float32)
    spec = _contracts.moe_swiglu_scaled(y.shape, y.dtype, has_s, vectorize=y.dtype in (mx.bfloat16, mx.float16))
    act, = dispatch(spec, y=y, idx=idx, gs=gs, c=_scalar_f32(post_scale),
                    gcap=_scalar_f32(gate_cap), ucap=_scalar_f32(up_cap))
    return act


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
    check_attn_res(streams, query)
    spec = _contracts.attn_res(streams[0].shape, len(streams) - 1, query.shape[0], regs, mx.float32)
    sources = {name: src.astype(mx.float32) for name, src in zip(spec.inputs[:-2], streams, strict=True)}
    out, = dispatch(spec, **sources, query=query.astype(mx.float32), scale=mx.array([scale], dtype=mx.float32))
    return out


def _h3_adaln(residual, branch, gate, row_map, weight, modulation,
              gate_slot, shift_slot, scale_slot, eps, *, quantize):
    config = h3_adaln_config(residual, branch, gate, row_map, weight, modulation,
                             gate_slot, shift_slot, scale_slot, eps)
    spec = _contracts.h3_adaln(config, quantize, mx.bfloat16, mx.int8, mx.float32)
    return tuple(dispatch(
        spec, residual=residual.astype(mx.bfloat16), branch=branch.astype(mx.bfloat16),
        gate_modulation=gate.astype(mx.bfloat16), row_map=row_map.astype(mx.uint32),
        weight=weight.astype(mx.bfloat16), norm_modulation=modulation.astype(mx.bfloat16),
        eps=mx.array([eps], dtype=mx.float32),
    ))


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
    The row map must contain valid zero-based condition indices.
    """
    return _h3_adaln(residual, branch, gate_modulation, row_map, weight, norm_modulation,
                     gate_slot, shift_slot, scale_slot, eps, quantize=False)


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
    norm_mode: str = "h3",
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused MiniMax-H3 cooperative BF16 QKV split + Q/K RMSNorm + split-half RoPE (D=128).

    The default ``norm_mode="h3"`` retains serial FP32 accumulation.
    ``"mlx"`` uses a parallel reduction and BF16 rounding before and after
    the norm weight. It requires a rotary half width divisible by four.
    ``qkv`` has shape ``[SEQ, 3 * HEADS * 128]``.
    ``rope_cos``, ``rope_sin`` have shape ``[SEQ, ROPE_HALF]`` (bfloat16).
    Returns ``(query, key, value)`` with shape ``[SEQ, HEADS, 128]`` in bfloat16.
    """
    name = check_h3_qkv(qkv, q_weight, k_weight, rope_cos, rope_sin, num_heads, grouped, eps, norm_mode)
    spec = _contracts.h3_qkv(name, qkv.shape[0], num_heads, rope_cos.shape[1], grouped, mx.bfloat16)
    return tuple(dispatch(
        spec, qkv=qkv.astype(mx.bfloat16), q_weight=q_weight.astype(mx.bfloat16), k_weight=k_weight.astype(mx.bfloat16),
        rope_cos=rope_cos.astype(mx.bfloat16), rope_sin=rope_sin.astype(mx.bfloat16),
        eps=mx.array([eps], dtype=mx.float32),
    ))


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
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError(f"h3_quantize_bf16_int8_rows expects 2D [ROWS, WIDTH], got {x.shape}")
    spec = _contracts.h3_quantize(*x.shape, mx.int8, mx.float32)
    q, scales = dispatch(spec, input=x.astype(mx.bfloat16))
    return q, scales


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
    The row map must contain valid zero-based condition indices.
    """
    return _h3_adaln(residual, branch, gate_modulation, row_map, weight, norm_modulation,
                     gate_slot, shift_slot, scale_slot, eps, quantize=True)


def paged_attention_decode(
    query: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    block_tables: mx.array,
    context_lens: mx.array,
    *,
    scale: Optional[float] = None,
    splits: int | str = 1,
) -> mx.array:
    """8-SIMD-group online-softmax GQA PagedAttention decode (read-only KV cache).

    ``splits=1`` uses one dispatch. Larger values (up to 256) stripe the
    context and reduce FP32 partials, using 4 * B * HQ * splits * (D + 2)
    bytes of scratch. The reduction order can change rounding.
    ``splits="auto"`` uses measured BF16 shapes on Apple M4 and applegpu_g17d,
    or one dispatch otherwise. It uses table capacity without reading lengths.
    Keep one dispatch for short requests using oversized tables.
    Empty contexts give zero. Head dimensions must be multiples of 32 up to 512.
    Page IDs outside the physical pool are ignored.
    ``query``: ``[BATCH, HQ, HEAD_DIM]`` (BF16/F16/F32).
    ``k_cache``, ``v_cache``: ``[NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM]``.
    ``block_tables``: ``[BATCH, MAX_BLOCKS_PER_SEQ]`` int32.
    ``context_lens``: ``[BATCH]`` int32.
    """
    auto = isinstance(splits, str) and splits == "auto"
    if auto:
        splits = 1
    sc = check_paged_decode(query, k_cache, v_cache, block_tables, context_lens, scale, splits)
    if auto and query.dtype == mx.bfloat16:
        splits = device.paged_splits(query.shape, k_cache.shape, block_tables.shape[1], mx.__version__)
    if query.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError("expected BF16, F16 or F32 query dtype")
    return _paged_decode(query, k_cache, v_cache, block_tables, context_lens, sc, splits)


@mx.compile
def _paged_decode(query, k_cache, v_cache, block_tables, context_lens, sc, splits):
    # Specialize on shapes and scalar options. Page IDs and valid lengths
    # stay device inputs, so the same graph can be used across decode steps.
    batch, hq, dim = query.shape
    _, block_size, hkv, _ = k_cache.shape
    passes = _contracts.paged_decode(batch, hq, hkv, dim, block_size, block_tables.shape[1],
                                     splits, query.dtype, mx.float32)
    result, = dispatch(
        passes[0], query=query, k_cache=k_cache, v_cache=v_cache,
        block_tables=block_tables.astype(mx.int32), context_lens=context_lens.astype(mx.int32),
        scale=mx.array([sc], dtype=mx.float32),
    )
    if len(passes) == 2:
        result, = dispatch(passes[1], partials=result)
    return result
