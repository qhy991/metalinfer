"""Gated DeltaNet MLX operators backed by shared Metal sources."""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Optional

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source, read_include
from ._validation import check_gdn_prep
from .device import architecture


def _qk_dtype(variant):
    if variant not in ("qwen3_5", "qwen4"):
        raise ValueError("GDN variant must be qwen3_5 or qwen4")
    return mx.float32 if variant == "qwen4" else mx.bfloat16


def _gdn_input_dims(qkv, a, b, history, conv_weight, a_log, dt_bias, *, weights=False):
    if qkv.ndim != 3 or dt_bias.ndim != 1:
        raise ValueError("GDN projections must have batch, sequence and channel dimensions")
    batch, length, channels = qkv.shape
    hv = dt_bias.shape[0]
    hk = (channels - hv * 128) // 256
    if (min(batch, length, hk, hv) < 1 or hv % hk or channels != (2 * hk + hv) * 128
            or (not weights and (a.shape != (batch, length, hv) or b.shape != a.shape))
            or a_log.shape != (hv,)
            or conv_weight.shape not in ((channels, 4), (channels, 4, 1))
            or history.shape != (batch, 3, channels)):
        raise ValueError("incompatible GDN head, projection, tap or history shapes")
    if (any(t.dtype != mx.bfloat16 for t in (qkv, history, conv_weight, dt_bias))
            or (not weights and (a.dtype != mx.bfloat16 or b.dtype != mx.bfloat16))
            or a_log.dtype not in (mx.float32, mx.bfloat16)):
        raise ValueError("GDN expects BF16 operands and BF16 or F32 A_log")
    return hk, hv


@lru_cache(maxsize=1)
def _gdn_inputs_kernel():
    return compile_kernel(
        "metalinfer_gdn_prefill_inputs",
        ("qkv", "a_in", "b_in", "history", "conv_w", "A_log", "dt_bias"),
        ("q", "k", "v", "g", "beta", "next_history"),
        read_gpu_source("gdn_prefill_inputs.metal"),
        header=read_include("bf16_math.h") + "\n" + read_include("gdn_mlx.h"),
    )


def gdn_prefill_inputs(qkv: mx.array, a: mx.array, b: mx.array, history: mx.array,
                       conv_weight: mx.array, a_log: mx.array, dt_bias: mx.array, *,
                       variant: str = "qwen3_5"
                       ) -> tuple[mx.array, ...]:
    """Prepare a BF16 GDN chunk, including the three preceding QKV rows.

    QKV is [B, L, (2 * Hk + Hv) * 128], A and B are [B, L, Hv].
    Four taps are contiguous per channel. Returns (Q, K, V, decay, beta,
    next_history) with MLX-LM rounding and FP32 decay. Q already includes
    the readout scale. Supply zero history for the first chunk.
    The qwen4 variant keeps Q/K normalization and softplus in FP32.
    """
    args = [qkv, a, b, history, conv_weight, a_log, dt_bias]
    hk, hv = _gdn_input_dims(*args)
    batch, length, channels = qkv.shape
    key_shape = (batch, length, hk, 128)
    qk = _qk_dtype(variant)
    return tuple(_gdn_inputs_kernel()(
        inputs=args, template=[("HK", hk), ("HV", hv), ("C", channels), ("QK", qk)],
        grid=(32, length, batch * (2 * hk + hv)), threadgroup=(32, 4, 1),
        output_shapes=[key_shape, key_shape, (batch, length, hv, 128), a.shape, b.shape, history.shape],
        output_dtypes=[qk, qk, mx.bfloat16, mx.float32, mx.bfloat16, mx.bfloat16],
    ))


@lru_cache(maxsize=1)
def _gdn_prefill_kernel():
    return compile_kernel(
        "metalinfer_gated_delta_prefill", ("q", "k", "v", "g", "beta", "state"),
        ("y", "next_state"), read_gpu_source("gated_delta_prefill.metal"),
        header=read_include("gdn_mlx.h"),
    )


def gated_delta_prefill(q: mx.array, k: mx.array, v: mx.array, g: mx.array,
                        beta: mx.array, state: mx.array, *, lanes: Optional[int] = None
                        ) -> tuple[mx.array, mx.array]:
    """Unmasked BF16 Gated DeltaNet recurrence with an FP32 decay and state.

    Q and K must already be normalized, with the readout scale in Q.
    They have shape [B, L, Hk, 128]. V has shape [B, L, Hv, 128], g and
    beta [B, L, Hv], and state [B, Hv, 128, 128]. Returns (Y, next_state).
    By default use four lanes, or eight on measured Qwen4 FP32 Q/K shapes.
    """
    if (q.ndim != 4 or v.ndim != 4
            or lanes is not None and (lanes not in (4, 8, 16, 32) or type(lanes) is not int)):
        raise ValueError("expected 4D Q and V and 4, 8, 16 or 32 lanes")
    batch, length, hk, dim = q.shape
    hv = v.shape[2]
    if lanes is None:
        tuned = ((batch, hk, hv) == (1, 16, 32) and length in (128, 1024, 2048)
                 and q.dtype == mx.float32 and mx.__version__ == "0.32.5"
                 and architecture() == "applegpu_g17d")
        lanes = 8 if tuned else 4
    if (min(batch, length, hk, hv) < 1 or hv % hk or dim != 128 or q.shape != k.shape
            or v.shape != (batch, length, hv, 128) or state.shape != (batch, hv, 128, 128)
            or g.shape != (batch, length, hv) or beta.shape != g.shape):
        raise ValueError("incompatible Gated DeltaNet prefill head, gate or state shapes")
    if (q.dtype not in (mx.bfloat16, mx.float32) or k.dtype != q.dtype
            or v.dtype != mx.bfloat16 or beta.dtype != mx.bfloat16
            or state.dtype != mx.float32 or g.dtype != mx.float32):
        raise ValueError("expected matching BF16 or F32 Q/K, BF16 V and beta, F32 decay and state")
    y, next_state = _gdn_prefill_kernel()(
        inputs=[q, k, v, g, beta, state],
        template=[("HK", hk), ("HV", hv), ("LANES", lanes)],
        grid=(32, 4 * lanes, batch * hv), threadgroup=(32, 2, 1),
        output_shapes=[v.shape, state.shape], output_dtypes=[mx.bfloat16, mx.float32],
    )
    return y, next_state


@lru_cache(maxsize=3)
def _gdn_step_kernel(mode):
    header = read_include("bf16_math.h") + "\n" + read_include("gdn_mlx.h")
    extra = ()
    if mode:
        extra = ("gate_x",)
        header += f"\n#define MI_GDN_{mode}_GATES 1\n"
    if mode == "Q4":
        header += read_include("affine_q4.h")
        extra += ("a_scale", "a_bias", "b_scale", "b_bias")
    return compile_kernel(
        "metalinfer_gdn_decode_step" + mode,
        ("qkv", "z", "a_in", "b_in", "conv_state", "conv_w", "state_in",
         "A_log", "dt_bias", "norm_w", "params_f", *extra),
        ("out", "conv_out", "state_out"),
        read_gpu_source("gdn_decode_step.metal"),
        header=header,
    )


def _decode_weights(x, a, b, hk, hv, variant):
    if x.ndim != 3 or x.shape[:2] != (1, 1) or x.dtype != mx.bfloat16 or hk != 16:
        raise ValueError("expected one BF16 gate input [1,1,K] and 16 key heads")
    width = x.shape[2]
    if (variant, width, hv) in (("qwen3_5", 1024, 16), ("qwen4", 2048, 32)):
        if any(not isinstance(w, mx.array) or w.shape != (hv, width) or w.dtype != mx.bfloat16
               for w in (a, b)):
            raise ValueError("expected BF16 gate matrices [Hv,K]")
        return "BF16", a, b, (x,)
    if (variant, width, hv) == ("qwen3_5", 4096, 32):
        for triple in (a, b):
            if not isinstance(triple, (tuple, list)) or len(triple) != 3:
                raise ValueError("expected affine Q4 weight, scale and bias triples")
            w, s, bias = triple
            if (w.shape != (hv, width // 8) or w.dtype != mx.uint32
                    or s.shape != (hv, width // 64) or bias.shape != s.shape
                    or s.dtype != mx.bfloat16 or bias.dtype != mx.bfloat16):
                raise ValueError("expected U32 gate matrices with group-64 BF16 scales and biases")
        return "Q4", a[0], b[0], (x, *a[1:], *b[1:])
    raise ValueError("unsupported GDN gate input width or head configuration")


_Gate = mx.array | tuple[mx.array, mx.array, mx.array]


def gdn_decode_step(qkv: mx.array, z: mx.array, a: _Gate, b: _Gate,
                    history: mx.array, conv_weight: mx.array, state: mx.array,
                    a_log: mx.array, dt_bias: mx.array, norm_weight: mx.array,
                    *, eps: float = 1e-6, variant: str = "qwen3_5",
                    gate_input: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
    """One unmasked BF16 Gated DeltaNet token with an FP32 recurrent state.

    QKV is [1, 1, C], Z [1, 1, Hv, 128], A and B [1, 1, Hv].
    C = (2 * Hk + Hv) * 128. Four convolution taps are contiguous per
    channel. The input and returned caches are [1, 3, C] and [1, Hv, 128, 128].
    Returns (gated normalized output, new history, new state). The default
    uses SiLU. The qwen4 variant uses FP32 Q/K and softplus, and sigmoid.
    With gate_input [1,1,K], pass A and B weights instead of projections.
    Supported gates are BF16 [16,1024] or [32,2048] (qwen4), or affine
    Q4 (weight, scales, biases) triples for K=4096, Hv=32, groups of 64.
    """
    if gate_input is None and (not isinstance(a, mx.array) or not isinstance(b, mx.array)):
        raise ValueError("expected projected gates when gate_input is absent")
    hk, hv = _gdn_input_dims(qkv, a, b, history, conv_weight, a_log, dt_bias, weights=gate_input is not None)
    mode, extra, options = "", (), []
    if gate_input is not None:
        mode, a, b, extra = _decode_weights(gate_input, a, b, hk, hv, variant)
        options = [("IN", gate_input.shape[-1])]
    channels = qkv.shape[-1]
    if (qkv.shape[:2] != (1, 1) or z.shape != (1, 1, hv, 128)
            or state.shape != (1, hv, 128, 128) or norm_weight.shape != (128,)):
        raise ValueError("expected one GDN token with matching gate, state and norm shapes")
    if (z.dtype != mx.bfloat16 or state.dtype != mx.float32
            or norm_weight.dtype not in (mx.float32, mx.bfloat16)):
        raise ValueError("GDN expects BF16 Z, F32 state and BF16 or F32 norm weights")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    y, next_history, next_state = _gdn_step_kernel(mode)(
        inputs=[qkv, z, a, b, history, conv_weight, state, a_log, dt_bias, norm_weight,
                mx.array([eps], dtype=mx.float32), *extra],
        template=[("T", mx.bfloat16), ("W", norm_weight.dtype), ("C", channels),
                  ("QK", _qk_dtype(variant)), ("SIGMOID", variant == "qwen4"),
                  ("DK", 128), ("DV", 128), ("HK", hk), ("HV", hv), *options],
        grid=(512, 1, hv), threadgroup=(512, 1, 1),
        output_shapes=[z.shape, history.shape, state.shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
    )
    return y, next_history, next_state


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
    check_gdn_prep(x, weight, num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps, q_scale, k_scale)
    squeeze = x.ndim == 2
    x2 = x if squeeze else x.reshape(x.shape[1], x.shape[2])
    length, channels = x2.shape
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


def gdn_input_gemv(x: mx.array, w_qkv: mx.array, w_z: mx.array, w_a: mx.array, w_b: mx.array
                   ) -> tuple[mx.array, ...]:
    """Project one BF16 [1, 1, K] token for a 128-wide Gated DeltaNet.

    The four weights stay separate in [out, K] order. Both gate matrices
    use split K. Returns the first four operands of gdn_decode_step.
    """
    if (x.ndim != 3 or x.shape[:2] != (1, 1) or w_a.ndim != 2 or w_qkv.ndim != 2
            or w_b.shape != w_a.shape):
        raise ValueError("expected one GDN token and matching [heads, K] gate projections")
    k = x.shape[-1]
    hv = w_a.shape[0]
    hk = (w_qkv.shape[0] // 128 - hv) // 2
    if (hk < 1 or hv < 4 or hv % hk or k % 128 or not 16 * hv <= k < 16 * hv * 128
            or w_qkv.shape != ((2 * hk + hv) * 128, k) or w_z.shape != (hv * 128, k)
            or w_a.shape[1] != k):
        raise ValueError("incompatible GDN projection shapes or width for split K")
    if any(t.dtype != mx.bfloat16 for t in (x, w_qkv, w_z, w_a, w_b)):
        raise ValueError("gdn_input_gemv requires BF16 input and weights")
    return _gdn_input_gemv(x, w_qkv, w_z, w_a, w_b, hk, hv, 4)


@mx.compile
def _gdn_input_gemv(x, w_qkv, w_z, w_a, w_b, hk, hv, tm):
    kernel = compile_kernel(
        "metalinfer_gdn_input_gemv", ("x", "w_qkv", "w_z", "w_a", "w_b"),
        ("qkv", "z", "a_out", "b_out"), read_gpu_source("gdn_input_gemv.metal"),
        header=read_include("multirow_gemv.h"),
    )
    channels = (2 * hk + hv) * 128
    groups = (channels + hv * 128) // (8 * tm) + 2 * ((hv + 3) // 4)
    return tuple(kernel(
        inputs=[x, w_qkv, w_z, w_a, w_b],
        template=[("IN", x.shape[-1]), ("HK", hk), ("HV", hv), ("TM", tm)],
        grid=(256 * groups, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, channels), (1, 1, hv, 128), (1, 1, hv), (1, 1, hv)],
        output_dtypes=[mx.bfloat16] * 4,
    ))


def gdn_output(x: mx.array, z: mx.array, norm_weight: mx.array, *, eps: float = 1e-6,
               variant: str = "qwen3_5") -> mx.array:
    """Normalize BF16 GDN heads and apply FP32 SiLU or the qwen4 sigmoid.

    Both x and z are [batch, length, value_heads, 128]. The RMSNorm scale
    is [128] and sets the rounding precision before the gate.
    """
    if (x.ndim != 4 or not x.size or x.shape[-1] != 128 or z.shape != x.shape
            or x.dtype != mx.bfloat16 or z.dtype != mx.bfloat16):
        raise ValueError("expected matching BF16 x and z [batch, length, value_heads, 128]")
    if norm_weight.shape != (128,) or norm_weight.dtype not in (mx.bfloat16, mx.float32):
        raise ValueError("expected BF16 or FP32 RMSNorm weight [128]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    _qk_dtype(variant)
    return _gdn_output(x, z, norm_weight, eps, variant == "qwen4")


@mx.compile
def _gdn_output(x, z, norm_weight, eps, sigmoid):
    kernel = compile_kernel(
        "metalinfer_gdn_output", ("x", "z", "norm_w", "params_f"), ("out",),
        read_gpu_source("gdn_output.metal"), header=read_include("gdn_mlx.h"),
    )
    return kernel(
        inputs=[x, z, norm_weight, mx.array([eps], mx.float32)],
        template=[("W", norm_weight.dtype), ("SIGMOID", sigmoid)],
        grid=(x.size // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.bfloat16],
    )[0]
