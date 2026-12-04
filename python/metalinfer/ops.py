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
) -> mx.array:
    """Decode-bit-exact multi-row GEMV computing ``x @ w.T`` for small ``R`` (1..16).

    Args:
        w: Weight matrix ``[N, K]``.
        x: Activations ``[R, K]`` (or ``[K]``).
    """
    squeeze = x.ndim == 1
    x2 = x.reshape(1, -1) if squeeze else x
    rows, k = int(x2.shape[0]), int(x2.shape[1])
    n_out = int(w.shape[0])
    if rows > 16 or int(w.shape[1]) != k:
        if auto_fallback and int(w.shape[1]) == k:
            out = x2 @ w.T
            return out[0] if squeeze else out
        raise ValueError(f"multirow_gemv expects R<=16 and matching K, got w={w.shape}, x={x.shape}")

    if x2.dtype != w.dtype:
        x2 = x2.astype(w.dtype)
    bm, bn, sm, sn, tm, tn = gemv_params(n_out, k)
    per_tgp = bm * sm * tm
    threads = 32 * bn * bm
    n_tgp = (n_out + per_tgp - 1) // per_tgp

    kernel = compile_kernel(
        name="metalinfer_multirow_gemv",
        input_names=("mat", "vec"),
        output_names=("out",),
        source=read_gpu_source("multirow_gemv_bf16.metal"),
    )
    out = kernel(
        inputs=[w, x2],
        template=[
            ("T", w.dtype),
            ("R", rows),
            ("IN", k),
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
        output_dtypes=[w.dtype],
    )[0]
    return out[0] if squeeze else out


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
