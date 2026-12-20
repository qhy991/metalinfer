"""Compressed-key scoring, block selection and gated attention for QSA."""
from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx

from . import _contracts, device
from ._loader import dispatch


@lru_cache(maxsize=32)
def _score_params(rows, keys, compression, first_query):
    return mx.array([rows, keys, compression, first_query], mx.uint32)


def qsa_indexer_scores(q: mx.array, k: mx.array, *, compression: int = 4, first_query: int = 0,
                       implementation: str = "auto") -> mx.array:
    """Score compressed keys [N,128] against four BF16 query heads [4,M,128].

    Returns FP32 scores [M,N], summing the four positive dot products
    and scaling by 1/sqrt(128). Incomplete or future blocks get -FLT_MAX.
    """
    if (q.ndim != 3 or q.shape[0] != 4 or q.shape[2] != 128 or not q.size or k.ndim != 2
            or k.shape[1] != 128 or not k.size or q.dtype != mx.bfloat16 or k.dtype != mx.bfloat16):
        raise ValueError("expected BF16 queries [4,M,128] and keys [N,128]")
    rows, keys = q.shape[1], k.shape[0]
    if (type(compression) is not int or not 0 < compression < 2**32
            or type(first_query) is not int or not 0 <= first_query < 2**32 - rows):
        raise ValueError("invalid compression or first query position")
    if implementation not in ("auto", "simd", "mpp"):
        raise ValueError("expected auto, simd or mpp")
    mpp = device.qsa_indexer_mpp(rows, keys, implementation, mx.__version__,
                                  compression=compression, first_query=first_query)
    if implementation == "mpp" and not mpp:
        raise ValueError("MPP requires multiples of 32 rows and 64 keys")
    params = _score_params(rows, keys, compression, first_query)
    spec = _contracts.qsa_indexer(rows, keys, mpp, mx.float32)
    scores, = dispatch(spec, q=q, k=k, params=params)
    return scores[0]


def qsa_block_mask(scores: mx.array, top_k: int, *, tail: int = 0) -> mx.array:
    """Select up to top_k four-token blocks per row, breaking ties by block ID.

    FP32 scores [M,N] use -FLT_MAX for causal exclusions. Nonfinite scores
    are also excluded. The Boolean mask [M,4*N+tail] includes any explicit
    0..3 trailing tokens in every row, for a partially filled decode block.
    """
    if (scores.ndim != 2 or not scores.size or scores.dtype != mx.float32
            or scores.shape[1] > 32768):
        raise ValueError("expected FP32 scores [M,N] with 1..32768 blocks")
    rows, n = scores.shape
    if (type(top_k) is not int or not 1 <= top_k <= n
            or type(tail) is not int or not 0 <= tail < 4):
        raise ValueError("expected 1 <= top_k <= blocks and 0 <= tail < 4")
    spec = _contracts.qsa_mask(rows, n, top_k, tail, device.qsa_mask_groups(n), mx.bool_)
    return dispatch(spec, scores=scores)[0]


def _check_rotation(positions, inv_freq, eps, rows):
    if positions.shape != (rows,) or positions.dtype != mx.uint32:
        raise ValueError("expected one uint32 position per query row")
    if inv_freq.shape != (32,) or inv_freq.dtype != mx.float32:
        raise ValueError("expected FP32 inverse rotary frequencies [32]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")


def _mlx_rotate(x, scale, positions, inv_freq, eps):
    norm = mx.fast.rms_norm(x.astype(mx.float32), scale, eps).astype(mx.bfloat16)
    left, right, tail = mx.split(norm, [32, 64], axis=-1)
    angle = positions.astype(mx.float32)[:, None, None] * inv_freq
    c, s = mx.cos(angle), mx.sin(angle)
    left, right = left.astype(mx.float32), right.astype(mx.float32)
    rotated = mx.concatenate((left * c - right * s, left * s + right * c), axis=-1)
    return mx.concatenate((rotated.astype(mx.bfloat16), tail), axis=-1)


def qsa_prep_qk(q_proj: mx.array, k_proj: mx.array, q_scale: mx.array, k_scale: mx.array,
                positions: mx.array, inv_freq: mx.array, *, eps: float = 1e-6
                ) -> tuple[mx.array, mx.array]:
    """Prepare BF16 Q and K for gated attention with 256-wide heads.

    Q projection [L,Hq,512] stores a query then a gate within each head.
    K is [L,Hkv,256]. Supply FP32 RMSNorm scales [256], uint32 positions
    [L] and inverse frequencies [32]. Rotate the first 64 channels after
    BF16 rounding. Return [1,H,L,256] for each head count. Gates remain
    in the original projection.
    """
    if (q_proj.ndim != 3 or k_proj.ndim != 3 or not q_proj.size or not k_proj.size
            or q_proj.shape[0] != k_proj.shape[0] or q_proj.shape[1] % k_proj.shape[1]
            or q_proj.shape[2] != 512 or k_proj.shape[2] != 256
            or q_proj.dtype != mx.bfloat16 or k_proj.dtype != mx.bfloat16):
        raise ValueError("expected BF16 [L,Hq,512] and [L,Hkv,256] with Hq divisible by Hkv")
    if any(t.shape != (256,) or t.dtype != mx.float32 for t in (q_scale, k_scale)):
        raise ValueError("expected FP32 RMSNorm scales [256]")
    rows, hq, _ = q_proj.shape
    hk = k_proj.shape[1]
    _check_rotation(positions, inv_freq, eps, rows)
    if not device.qsa_fused_rotation(mx.__version__, on_gpu=mx.default_device() == mx.gpu):
        q = _mlx_rotate(q_proj[..., :256], q_scale, positions, inv_freq, eps)
        k = _mlx_rotate(k_proj, k_scale, positions, inv_freq, eps)
        return mx.contiguous(q.swapaxes(0, 1)[None]), mx.contiguous(k.swapaxes(0, 1)[None])
    spec = _contracts.qsa_prep(rows, hq, hk, mx.bfloat16)
    return tuple(dispatch(spec, q_proj=q_proj, k_proj=k_proj, q_scale=q_scale, k_scale=k_scale,
                          positions=positions, inv_freq=inv_freq, eps=mx.array([eps], mx.float32)))


def qsa_decode_scores(q: mx.array, pooled_keys: mx.array, q_scale: mx.array,
                      positions: mx.array, inv_freq: mx.array, *, eps: float = 1e-6) -> mx.array:
    """Normalize and rotate four raw BF16 index heads [4,128] for one token.

    FP32 q_scale is [128]. Provide one uint32 position and 32 FP32 inverse
    frequencies. Keys [N,128] are prepared BF16 complete blocks. Return
    FP32 [1,N] scores for all supplied blocks, without causal masking.
    """
    if (q.shape != (4, 128) or pooled_keys.ndim != 2 or pooled_keys.shape[1] != 128
            or not pooled_keys.size or q.dtype != mx.bfloat16 or pooled_keys.dtype != mx.bfloat16):
        raise ValueError("expected BF16 query [4,128] and keys [N,128]")
    if q_scale.shape != (128,) or q_scale.dtype != mx.float32:
        raise ValueError("expected FP32 RMSNorm scale [128]")
    _check_rotation(positions, inv_freq, eps, 1)
    if not device.qsa_fused_rotation(mx.__version__, on_gpu=mx.default_device() == mx.gpu):
        rotated = _mlx_rotate(q[None], q_scale, positions, inv_freq, eps)[0]
        dots = rotated.astype(mx.float32) @ pooled_keys.astype(mx.float32).T
        return mx.sum(mx.maximum(dots, 0), axis=0, keepdims=True) / math.sqrt(128)
    spec = _contracts.qsa_decode_scores(pooled_keys.shape[0], mx.float32)
    return dispatch(spec, q_raw=q, pooled_keys=pooled_keys, q_scale=q_scale,
                    positions=positions, inv_freq=inv_freq, eps=mx.array([eps], mx.float32))[0]


def qsa_gated_attention(q: mx.array, k: mx.array, v: mx.array, q_proj: mx.array,
                        mask: mx.array | None = None, *, scale: float = 0.0625,
                        splits: int | None = None) -> mx.array:
    """One BF16 decode query with interleaved Q/gate and optional token mask.

    Q is [1,Hq,1,256], K/V are [1,Hkv,N,256] and q_proj is [1,Hq,512].
    Supply a shared Boolean mask of N tokens with optional singleton leading
    dimensions. The output [1,1,Hq*256] is zero for an empty selection.
    Partitions accumulate in FP32 and store BF16 partial outputs, so different
    split counts may produce different rounding. The default keeps stock
    MLX attention outside the measured 16:2 decode configuration. Supply
    an explicit split count to run the Metal operator directly.
    """
    if (q.ndim != 4 or not q.size or q.shape[0] != 1 or q.shape[2:] != (1, 256)
            or k.ndim != 4 or not k.size or k.shape[0] != 1 or k.shape[-1] != 256
            or v.shape != k.shape or q.shape[1] % k.shape[1] or q.shape[1] // k.shape[1] > 32
            or q_proj.shape != (1, q.shape[1], 512)
            or any(t.dtype != mx.bfloat16 for t in (q, k, v, q_proj))):
        raise ValueError("expected BF16 Q [1,Hq,1,256], K/V [1,Hkv,N,256] and Q/gate [1,Hq,512]")
    if splits is not None and (type(splits) is not int or not 32 <= splits <= 1024 or splits % 32):
        raise ValueError("splits must be a multiple of 32 in [32,1024]")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    if mask is not None:
        if (mask.dtype != mx.bool_ or mask.size != k.shape[2] or not mask.ndim
                or mask.shape[-1] != k.shape[2]):
            raise ValueError("expected a shared Boolean mask with one value per KV token")
        mask = mask.reshape(-1)
    if splits is None:
        n = k.shape[2]
        splits = device.qsa_attention_splits(n, q.shape[1], k.shape[1], scale, mx.__version__,
                                             masked=mask is not None, on_gpu=mx.default_device() == mx.gpu)
        if splits is None:
            visible = None if mask is None else mask.reshape(1, 1, 1, n)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=visible)
            return (y.reshape(1, -1, 256) * mx.sigmoid(q_proj[..., 256:])).reshape(1, 1, -1)
    return _gated_attention(q, k, v, q_proj, mask, scale, splits)


@mx.compile
def _gated_attention(q, k, v, q_proj, mask, scale, splits):
    first, merge = _contracts.qsa_attention(q.shape[1], k.shape[1], splits, mask is not None,
                                            mx.bfloat16, mx.float32)
    optional = {} if mask is None else {"mask": mask}
    partials, sums, maxs = dispatch(first, queries=q, keys=k, values=v,
                                    scale=mx.array([scale], mx.float32), **optional)
    return dispatch(merge, partials=partials, sums=sums, maxs=maxs, q_proj=q_proj)[0]
