"""Compressed-key scoring, block selection and gated attention for QSA."""
from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx

from .device import architecture
from ._loader import compile_kernel, read_gpu_source, read_include


@lru_cache(maxsize=32)
def _score_params(rows, keys, compression, first_query):
    return mx.array([rows, keys, compression, first_query], mx.uint32)


def _indexer_mpp(q, k, params, bm, bn, bk, sg):
    rows, keys = q.shape[1], k.shape[0]
    kernel = compile_kernel(
        "metalinfer_qsa_indexer_scores_mpp", ("q", "k", "params"), ("out",),
        read_gpu_source("qsa_indexer_scores_mpp.metal"), header=read_include("metal_tensor_mpp.h"),
    )
    return kernel(
        inputs=[q, k, params], template=[("BM", bm), ("BN", bn), ("BK", bk), ("SG", sg)],
        grid=(sg * 32 * (keys // bn), rows // bm, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, keys)], output_dtypes=[mx.float32],
    )[0]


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
    full = rows % 32 == 0 and keys % 64 == 0
    if implementation == "mpp" and not full:
        raise ValueError("MPP requires multiples of 32 rows and 64 keys")
    params = _score_params(rows, keys, compression, first_query)
    if implementation == "mpp" or (implementation == "auto" and full and architecture() == "applegpu_g17d"
                                   and mx.__version__ == "0.32.5"):
        return _indexer_mpp(q, k, params, 32, 64, 64, 4)
    kernel = compile_kernel(
        "metalinfer_qsa_indexer_scores", ("q", "k", "params"), ("out",),
        read_gpu_source("qsa_indexer_scores.metal"),
    )
    return kernel(
        inputs=[q, k, params], grid=(32 * ((keys + 7) // 8), (rows + 1) // 2, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, keys)], output_dtypes=[mx.float32],
    )[0]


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
    # The 1024-thread schedule is qualified only on g17d. Smaller groups
    # stream long runs directly from the score row.
    max_groups = 32 if n > 2048 and architecture() == "applegpu_g17d" else 8
    groups = min(max_groups, (n + 255) // 256)
    threads = 32 * groups
    items = (n + threads - 1) // threads
    kernel = compile_kernel(
        "metalinfer_qsa_block_mask", ("scores",), ("mask",),
        read_gpu_source("qsa_decode_select_mask.metal"), header=read_include("topk_radix.h"),
    )
    return kernel(
        inputs=[scores], template=[("GROUPS", groups), ("ITEMS", items), ("K", top_k), ("TAIL", tail)],
        grid=(threads, rows, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(rows, 4 * n + tail)], output_dtypes=[mx.bool_],
    )[0]


def _rotation_params(positions, inv_freq, eps, rows):
    if positions.shape != (rows,) or positions.dtype != mx.uint32:
        raise ValueError("expected one uint32 position per query row")
    if inv_freq.shape != (32,) or inv_freq.dtype != mx.float32:
        raise ValueError("expected FP32 inverse rotary frequencies [32]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    return positions, inv_freq, mx.array([eps], mx.float32)


def _fused_rotation_available():
    # Small differences in the rotary coefficients can change BF16 rounding
    # and the ranking of compressed keys. Qualify both stages together.
    return mx.default_device() == mx.gpu and mx.__version__ == "0.32.5" and architecture() == "applegpu_g17d"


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
    params = _rotation_params(positions, inv_freq, eps, rows)
    if not _fused_rotation_available():
        q = _mlx_rotate(q_proj[..., :256], q_scale, positions, inv_freq, eps)
        k = _mlx_rotate(k_proj, k_scale, positions, inv_freq, eps)
        return mx.contiguous(q.swapaxes(0, 1)[None]), mx.contiguous(k.swapaxes(0, 1)[None])
    kernel = compile_kernel(
        "metalinfer_qsa_prep_qk",
        ("q_proj", "k_proj", "q_scale", "k_scale", "positions", "inv_freq", "eps"),
        ("queries", "keys"), read_gpu_source("qsa_prep_qk.metal"), header=read_include("qsa_rope.h"),
    )
    return tuple(kernel(
        inputs=[q_proj, k_proj, q_scale, k_scale, *params], template=[("QH", hq), ("KH", hk)],
        grid=(32, hq + hk, rows), threadgroup=(32, 4, 1),
        output_shapes=[(1, h, rows, 256) for h in (hq, hk)], output_dtypes=[mx.bfloat16] * 2,
    ))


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
    params = _rotation_params(positions, inv_freq, eps, 1)
    if not _fused_rotation_available():
        rotated = _mlx_rotate(q[None], q_scale, positions, inv_freq, eps)[0]
        dots = rotated.astype(mx.float32) @ pooled_keys.astype(mx.float32).T
        return mx.sum(mx.maximum(dots, 0), axis=0, keepdims=True) / math.sqrt(128)
    blocks = pooled_keys.shape[0]
    kernel = compile_kernel(
        "metalinfer_qsa_decode_scores", ("q_raw", "pooled_keys", "q_scale", "positions", "inv_freq", "eps"),
        ("scores",), read_gpu_source("qsa_decode_index_score.metal"), header=read_include("qsa_rope.h"),
    )
    return kernel(
        inputs=[q, pooled_keys, q_scale, *params], grid=(128 * ((blocks + 3) // 4), 1, 1),
        threadgroup=(128, 1, 1), output_shapes=[(1, blocks)], output_dtypes=[mx.float32],
    )[0]


def _qsa_splits(length):
    # Partition count affects rounding of BF16 partials. This schedule
    # was checked against MLX on 16:2 attention, including both boundaries.
    if length >= 65536:
        return 1024
    return 512 if length >= 16384 else 128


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
        eligible = 1024 <= n < 16384 if mask is None else 2048 <= n <= 131072
        if (not eligible or (q.shape[1], k.shape[1]) != (16, 2) or mx.default_device() != mx.gpu
                or scale != 0.0625 or mx.__version__ != "0.32.5" or architecture() != "applegpu_g17d"):
            visible = None if mask is None else mask.reshape(1, 1, 1, n)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=visible)
            return (y.reshape(1, -1, 256) * mx.sigmoid(q_proj[..., 256:])).reshape(1, 1, -1)
        splits = _qsa_splits(n)
    # Dense GQA reuses each KV load across heads. The masked path
    # benefits more from keeping the full set of independent SIMD groups.
    hpt = 1
    if mask is None and q.shape[1] // k.shape[1] == 8:
        hpt = {128: 2, 512: 4, 1024: 4}.get(splits, 1)
    return _gated_attention(q, k, v, q_proj, mask, scale, splits, hpt)


@mx.compile
def _gated_attention(q, k, v, q_proj, mask, scale, splits, hpt):
    hq, hk = q.shape[1], k.shape[1]
    gqa = hq // hk // hpt
    name = "qsa_dense_sdpa_pass1" if mask is None else "qsa_masked_sdpa_pass1"
    names = ("queries", "keys", "values", "scale")
    inputs = [q, k, v, mx.array([scale], mx.float32)]
    if mask is not None:
        names += ("mask",)
        inputs.append(mask)
    first = compile_kernel(
        "metalinfer_" + name, names, ("partials", "sums", "maxs"),
        read_gpu_source(name + ".metal"), header=read_include("qsa_sdpa.h"), ensure_row_contiguous=False,
    )
    partials = first(
        inputs=inputs, template=[("BLOCKS", splits), ("HPT", hpt)],
        grid=(32 * hk, gqa, splits), threadgroup=(32, gqa, 1),
        output_shapes=[(hq, splits, 256), (hq, splits), (hq, splits)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
    )
    merge = compile_kernel(
        "metalinfer_qsa_sdpa_pass2_gate", ("partials", "sums", "maxs", "q_proj"), ("out",),
        read_gpu_source("qsa_sdpa_pass2_gate.metal"), header=read_include("bf16_math.h"),
    )
    return merge(
        inputs=[*partials, q_proj], template=[("BLOCKS", splits)],
        grid=(1024 * hq, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(1, 1, hq * 256)], output_dtypes=[mx.bfloat16],
    )[0]
