"""BF16 per-head Q/K normalization and half-split rotary embeddings."""
from __future__ import annotations

import math

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source, read_include
from .device import architecture


def _can_project_qk(batch, length, width, hq, hk, rotary):
    # MLX can split the reduction for a small output matrix. Even a single
    # BF16 rounding difference can affect every channel of a normalized head.
    if (batch != 1 or rotary != 128 or hk != 8 or mx.__version__ != "0.32.5"
            or architecture() != "applegpu_g17d"):
        return False
    return ((length, width, hq) == (4096, 4096, 32)
            or (length in (2048, 4096) and (width, hq) == (5120, 64)))


def project_qk_norm_rope(
    x: mx.array, proj_q: mx.array, proj_k: mx.array, wq: mx.array, wk: mx.array,
    coeff: mx.array, *, eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Project BF16 sequences to 128-wide Q/K heads and normalize and rotate.

    Supply [B, L, K] inputs and [H*128, K] weights for each projection.
    The scale vectors have length 128. A shared FP32 table [L, 64 or 128]
    stores cosine and sine halves. Outputs are head-major [B, H, L, 128].
    Only qualified shapes use the single-dispatch Metal 4 implementation.
    Other shapes use MLX projections followed by split_qk_norm_rope.
    """
    if x.ndim != 3 or min(x.shape) < 1 or any(
            p.ndim != 2 or not p.shape[0] or p.shape[0] % 128 or p.shape[1] != x.shape[-1]
            for p in (proj_q, proj_k)):
        raise ValueError("expected [B,L,K] and two [heads*128,K] projections")
    batch, length, width = x.shape
    hq, hk = proj_q.shape[0] // 128, proj_k.shape[0] // 128
    if hq % hk or wq.shape != (128,) or wk.shape != (128,):
        raise ValueError("incompatible GQA heads or normalization weights")
    if any(t.dtype != mx.bfloat16 for t in (x, proj_q, proj_k, wq, wk)):
        raise ValueError("expected BF16 input and projection and normalization weights")
    _check_rotary(coeff, length, eps)
    if not _can_project_qk(batch, length, width, hq, hk, coeff.shape[1]):
        q = (x @ proj_q.T).reshape(batch, length, hq, 128)
        k = (x @ proj_k.T).reshape(batch, length, hk, 128)
        return _split_qk_norm_rope(q, k, wq, wk, coeff, eps)
    op = compile_kernel(
        "metalinfer_mpp_project_qk_norm_rope", ("x", "proj_q", "proj_k", "wq", "wk", "coeff", "eps"),
        ("out_q", "out_k"), read_gpu_source("mpp_project_qk_norm_rope.metal"),
        header=read_include("metal_tensor_mpp.h") + "\n" + read_include("bf16_rope.h"),
    )
    return tuple(op(
        inputs=[x, proj_q, proj_k, wq, wk, coeff, mx.array([eps], mx.float32)],
        template=[("M", length), ("K", width), ("HQ", hq), ("HKV", hk)],
        grid=(128 * (length // 64), hq + hk, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, hq, length, 128), (1, hk, length, 128)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    ))


def _check_rotary(coeff, length, eps):
    if coeff.shape not in ((length, 64), (length, 128)) or coeff.dtype != mx.float32:
        raise ValueError("expected FP32 rotary coefficients [length, 64 or 128]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")


def split_qk_norm_rope(
    q: mx.array, k: mx.array, wq: mx.array, wk: mx.array, coeff: mx.array, *, eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Fuse BF16 Q/K RMSNorm, half-split RoPE and head-major layout.

    Q and K are [batch, length, heads, dim] with possibly different head
    counts. The two weights are [dim]. Supply an FP32 table [length, rotary]
    containing the cosines followed by the sines for each position. Only the
    first rotary channels rotate. The remaining channels are normalized.
    """
    if q.ndim != 4 or k.ndim != 4 or min(q.shape) < 1 or min(k.shape) < 1:
        raise ValueError("expected nonempty Q and K [batch, length, heads, dim]")
    batch, length, hq, dim = q.shape
    hkv = k.shape[2]
    if (dim not in (128, 256) or hq % hkv or k.shape != (batch, length, hkv, dim)
            or wq.shape != (dim,) or wk.shape != (dim,)):
        raise ValueError("incompatible GQA head or weight dimensions")
    _check_rotary(coeff, length, eps)
    if any(t.dtype != mx.bfloat16 for t in (q, k, wq, wk)):
        raise ValueError("expected BF16 queries, keys and weights")
    return _split_qk_norm_rope(q, k, wq, wk, coeff, eps)


@mx.compile
def _split_qk_norm_rope(q, k, wq, wk, coeff, eps):
    batch, length, hq, dim = q.shape
    hkv = k.shape[2]
    op = compile_kernel(
        "metalinfer_split_qk_norm_rope", ("q", "k", "wq", "wk", "coeff", "eps"),
        ("out_q", "out_k"), read_gpu_source("split_qk_norm_rope.metal"),
        header=read_include("bf16_rope.h"),
        ensure_row_contiguous=False,
    )
    return tuple(op(
        inputs=[q, k, wq, wk, coeff, mx.array([eps], mx.float32)],
        template=[("HQ", hq), ("HKV", hkv), ("LENGTH", length), ("DIM", dim), ("ROT", coeff.shape[1])],
        grid=(32 * batch * length * (hq + hkv), 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(batch, hq, length, dim), (batch, hkv, length, dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    ))
