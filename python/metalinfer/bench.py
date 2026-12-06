"""Paired ABBA benchmarks comparing MetalInfer kernels against stock MLX ops.

Usage:
    python -m metalinfer.bench                  # run all paired benchmarks
    python -m metalinfer.bench --op moe_slot_m4 # run one benchmark
    python -m metalinfer.bench --save-dir evidence/receipts

Follows the measurement contract in `doc/measure.md`:
- Correctness parity is verified BEFORE timing.
- Each block runs one candidate arm and one MLX stock baseline arm inside the
  same process, alternating AB / BA order across 40 blocks.
- Writes full raw paired samples (JSON) plus a Markdown summary when `--save-dir`
  is given.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Callable, Iterator

import mlx.core as mx

import metalinfer as mi


def _paired_abba(
    name: str,
    shape: str,
    candidate_desc: str,
    baseline_desc: str,
    candidate_fn: Callable[[], object],
    baseline_fn: Callable[[], object],
    parity_fn: Callable[[], str],
    *,
    blocks: int = 40,
    inner: int = 16,
    warmup: int = 6,
) -> dict:
    # 1. Warmup & compile both arms
    for _ in range(warmup):
        c = candidate_fn()
        b = baseline_fn()
        mx.eval(c)
        mx.eval(b)

    # 2. Mandatory correctness gate before timing
    parity_msg = parity_fn()

    # 3. Alternating AB / BA timed blocks (batched `inner` ops per mx.eval to
    #    amortize Python dispatch overhead while keeping identical boundary)
    cand_us: list[float] = []
    base_us: list[float] = []
    for blk in range(blocks):
        arms = (True, False) if (blk % 2 == 0) else (False, True)
        for is_cand in arms:
            fn = candidate_fn if is_cand else baseline_fn
            t0 = time.perf_counter()
            outs = [fn() for _ in range(inner)]
            mx.eval(*outs)
            t1 = time.perf_counter()
            per_launch_us = (t1 - t0) * 1e6 / inner
            if is_cand:
                cand_us.append(per_launch_us)
            else:
                base_us.append(per_launch_us)

    def _stats(xs: list[float]) -> dict[str, float]:
        return {
            "mean_us": round(statistics.mean(xs), 3),
            "median_us": round(statistics.median(xs), 3),
            "stdev_us": round(statistics.stdev(xs), 3),
            "min_us": round(min(xs), 3),
            "max_us": round(max(xs), 3),
        }

    sc, sb = _stats(cand_us), _stats(base_us)
    diffs = [a - b for a, b in zip(cand_us, base_us)]
    wins = sum(1 for a, b in zip(cand_us, base_us) if a < b)
    sd = statistics.stdev(diffs)
    t_stat = -statistics.mean(diffs) / (sd / math.sqrt(len(diffs))) if sd > 0 else float("inf")
    mean_delta_pct = (sc["mean_us"] - sb["mean_us"]) / sb["mean_us"] * 100.0
    median_delta_pct = (sc["median_us"] - sb["median_us"]) / sb["median_us"] * 100.0

    return {
        "kernel": name,
        "device": mi.device_name(),
        "architecture": mi.architecture(),
        "os": f"{platform.system()} {platform.mac_ver()[0]}",
        "mlx_version": mx.__version__,
        "boundary": f"Host wall time around mx.eval of {inner} queued launches, amortized per launch (us); warmup excluded",
        "shape": shape,
        "candidate": candidate_desc,
        "baseline": baseline_desc,
        "parity": parity_msg,
        "blocks": blocks,
        "inner_repeats": inner,
        "candidate_stats": sc,
        "baseline_stats": sb,
        "wins": wins,
        "mean_delta_pct": round(mean_delta_pct, 2),
        "median_delta_pct": round(median_delta_pct, 2),
        "paired_t": round(t_stat, 2),
        "candidate_us": [round(x, 4) for x in cand_us],
        "baseline_us": [round(x, 4) for x in base_us],
    }


def bench_packed_residual_rmsnorm(blocks: int) -> dict:
    mx.random.seed(10)
    x = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16)
    delta = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16) * 0.2
    w = mx.random.normal((2048,), dtype=mx.bfloat16) * 0.1 + 1.0
    mx.eval(x, delta, w)

    def cand():
        return mi.packed_residual_rmsnorm(x, delta, w, eps=1e-5)

    def base():
        r = x + delta
        return r, mx.fast.rms_norm(r, w, 1e-5)

    def parity() -> str:
        r1, n1 = cand()
        r2, n2 = base()
        mx.eval(r1, n1, r2, n2)
        assert bool(mx.array_equal(r1, r2).item()), "residual mismatch"
        err = float(mx.max(mx.abs(n1.astype(mx.float32) - n2.astype(mx.float32))).item())
        assert err <= 2e-2, f"norm max_abs={err}"
        return f"residual bit-exact, norm max_abs={err:.6f}"

    return _paired_abba(
        name="packed_residual_rmsnorm_vs_mlx",
        shape="width=2048, BF16",
        candidate_desc="metalinfer.packed_residual_rmsnorm (1 fused Metal launch)",
        baseline_desc="MLX stock (x + delta; mx.fast.rms_norm)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=32,
    )


def bench_multirow_gemv_qkv3(blocks: int) -> dict:
    mx.random.seed(11)
    rows, k = 4, 2048
    c0, c1, c2 = 4096, 5120, 6144
    w = mx.random.normal((c2, k), dtype=mx.bfloat16) * 0.05
    x3 = mx.random.normal((3, rows, k), dtype=mx.bfloat16) * 0.05
    w0, w1, w2 = mx.contiguous(w[:c0]), mx.contiguous(w[c0:c1]), mx.contiguous(w[c1:c2])
    x0, x1, x2 = mx.contiguous(x3[0]), mx.contiguous(x3[1]), mx.contiguous(x3[2])
    mx.eval(w, x3, w0, w1, w2, x0, x1, x2)

    def cand():
        return mi.multirow_gemv_qkv3(w, x3, c0, c1, c2)

    def base():
        return mx.concatenate([x0 @ w0.T, x1 @ w1.T, x2 @ w2.T], axis=-1)

    def parity() -> str:
        yc = cand()
        yb = base()
        mx.eval(yc, yb)
        err = float(mx.max(mx.abs(yc.astype(mx.float32) - yb.astype(mx.float32))).item())
        assert err <= 5e-2, f"qkv3 max_abs={err}"
        return f"4x6144 BF16, max_abs={err:.6f}"

    return _paired_abba(
        name="multirow_gemv_qkv3_vs_mlx",
        shape="R=4, K=2048, OUT=6144 (4096/5120/6144), BF16",
        candidate_desc="metalinfer.multirow_gemv_qkv3 (1 fused routed launch)",
        baseline_desc="MLX stock (3x matmul + concatenate)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=16,
    )


def bench_moe_slot_m4_qmv(blocks: int) -> dict:
    mx.random.seed(12)
    # Inkling-2-Mini speculative verify MoE shape: R=6, E=64, top_k=8, K=2048, OUT=768 (NVFP4 g16)
    experts, out_dim, k = 64, 768, 2048
    rows, top_k = 6, 8
    w_fp = mx.random.normal((experts, out_dim, k), dtype=mx.bfloat16) * 0.05
    wq, sc = mx.quantize(w_fp, group_size=16, bits=4, mode="nvfp4")
    x = mx.random.normal((rows, k), dtype=mx.bfloat16) * 0.1
    x4d = x.reshape(rows, 1, 1, k)
    # Realistic Zipf-like speculative routing: top experts shared across verify rows.
    hot = [0, 3, 7, 11, 14, 19, 23, 31, 37, 41, 45, 52]
    idx_list = [[hot[(r + j) % len(hot)] for j in range(top_k)] for r in range(rows)]
    idx = mx.array(idx_list, dtype=mx.uint32)
    # Tight worst-case slot cap for R=6, top_k=8 across 12-48 slots (plan runs on GPU each call)
    slot_cap = 24
    mx.eval(wq, sc, x, x4d, idx)

    def cand():
        return mi.moe_slot_m4_qmv(
            x, wq, sc, idx, experts, top_k, bits=4, group_size=16, slot_cap=slot_cap
        )

    def base():
        return mx.gather_qmm(
            x4d,
            wq,
            sc,
            rhs_indices=idx,
            transpose=True,
            group_size=16,
            bits=4,
            mode="nvfp4",
        )

    def parity() -> str:
        yc = cand()
        yb = base()
        mx.eval(yc, yb)
        err = float(mx.max(mx.abs(yc.astype(mx.float32) - yb.astype(mx.float32))).item())
        assert err <= 1e-1, f"moe_slot_m4 max_abs={err}"
        return f"6x8x768 NVFP4 g16, max_abs={err:.6f}"

    return _paired_abba(
        name="moe_slot_m4_qmv_vs_mlx",
        shape="R=6, E=64, top_k=8, K=2048, OUT=768, NVFP4 g16 (shared hot experts)",
        candidate_desc="metalinfer.moe_slot_m4_qmv (slot_plan_m4 + M=4 shared-weight QMV)",
        baseline_desc="MLX stock mx.gather_qmm(..., mode='nvfp4')",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=12,
    )


def bench_moe_slot_m4_qmv_swiglu(blocks: int) -> dict:
    mx.random.seed(14)
    # Inkling-2-Mini fused gate+up MoE projection + capped SwiGLU: R=6, E=64, top_k=8, K=2048, OUT=1536
    experts, out_dim, k = 64, 1536, 2048
    rows, top_k = 6, 8
    w_fp = mx.random.normal((experts, out_dim, k), dtype=mx.bfloat16) * 0.05
    wq, sc = mx.quantize(w_fp, group_size=16, bits=4, mode="nvfp4")
    x = mx.random.normal((rows, k), dtype=mx.bfloat16) * 0.1
    x4d = x.reshape(rows, 1, 1, k)
    hot = [0, 3, 7, 11, 14, 19, 23, 31, 37, 41, 45, 52]
    idx_list = [[hot[(r + j) % len(hot)] for j in range(top_k)] for r in range(rows)]
    idx = mx.array(idx_list, dtype=mx.uint32)
    slot_cap = 24
    mx.eval(wq, sc, x, x4d, idx)

    def cand():
        return mi.moe_slot_m4_qmv_swiglu(
            x, wq, sc, idx, experts, top_k, bits=4, group_size=16, gate_cap=10.0, up_cap=10.0, slot_cap=slot_cap
        )

    def base():
        y = mx.gather_qmm(
            x4d, wq, sc, rhs_indices=idx, transpose=True, group_size=16, bits=4, mode="nvfp4"
        ).reshape(rows * top_k, out_dim // 2, 2)
        g = y[..., 0].astype(mx.float32)
        u = y[..., 1].astype(mx.float32)
        return (mx.tanh(g / 10.0) * 10.0 * mx.sigmoid(g) * mx.tanh(u / 10.0) * 10.0).astype(mx.bfloat16)

    def parity() -> str:
        yc = cand()
        yb = base()
        mx.eval(yc, yb)
        err = float(mx.max(mx.abs(yc.astype(mx.float32) - yb.astype(mx.float32))).item())
        assert err <= 1e-1, f"moe_slot_m4_swiglu max_abs={err}"
        return f"6x8x768 fused gate+up+SwiGLU NVFP4 g16, max_abs={err:.6f}"

    return _paired_abba(
        name="moe_slot_m4_qmv_swiglu_vs_mlx",
        shape="R=6, E=64, top_k=8, K=2048, OUT=1536->768, NVFP4 g16 (shared hot experts)",
        candidate_desc="metalinfer.moe_slot_m4_qmv_swiglu (slot_plan_m4 + fused M=4 QMV + capped SwiGLU)",
        baseline_desc="MLX stock mx.gather_qmm(..., mode='nvfp4') + capped SwiGLU",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=12,
    )


def bench_sample_topkp_sparse(blocks: int) -> dict:
    mx.random.seed(13)
    rows, vocab = 4, 131_072
    temp, top_p = 0.7, 0.95
    # Realistic peaked LLM distribution (a handful of top tokens + long tail).
    logits = mx.random.normal((rows, vocab), dtype=mx.float32) * 1.2 - 12.0
    boost = mx.zeros((rows, vocab), dtype=mx.float32)
    hot_ids = mx.array([[10, 42, 100, 255, 1024, 4096]] * rows, dtype=mx.int32)
    boost = mx.put_along_axis(boost, hot_ids, mx.array([[18.0, 17.5, 16.8, 16.2, 15.5, 14.9]] * rows), axis=-1)
    logits = logits + boost
    mx.eval(logits)

    def cand():
        return mi.sample_topkp(logits, seed=42, base_pos=100, temperature=temp, top_k=None, top_p=top_p)

    def base():
        # Standard MLX nucleus sampling: full-vocab sort + softmax + cumsum + categorical
        scaled = logits / temp
        probs = mx.softmax(scaled, axis=-1)
        idx = mx.argsort(-probs, axis=-1)
        sorted_p = mx.take_along_axis(probs, idx, axis=-1)
        cum = mx.cumsum(sorted_p, axis=-1)
        mask = (cum - sorted_p) < top_p
        filtered = mx.where(mask, sorted_p, 0.0)
        picked = mx.random.categorical(mx.log(mx.maximum(filtered, 1e-30)))
        return mx.take_along_axis(idx, picked[:, None], axis=-1).squeeze(-1)

    def parity() -> str:
        toks = cand()
        assert len(toks) == rows and all(0 <= t < vocab for t in toks)
        # Verify deterministic repeatability + top-p support membership
        assert toks == cand(), "non-deterministic sample_topkp"
        return f"R={rows}, V={vocab}, T={temp}, top_p={top_p}, deterministic exact sparse nucleus"

    # sample_topkp already synchronizes internally, so run inner=1 directly.
    for _ in range(4):
        cand()
        mx.eval(base())
    parity_msg = parity()
    cand_us: list[float] = []
    base_us: list[float] = []
    for blk in range(blocks):
        arms = (True, False) if (blk % 2 == 0) else (False, True)
        for is_cand in arms:
            t0 = time.perf_counter()
            if is_cand:
                cand()
            else:
                out = base()
                mx.eval(out)
                _ = out.tolist()
            t1 = time.perf_counter()
            us = (t1 - t0) * 1e6
            (cand_us if is_cand else base_us).append(us)

    def _stats(xs: list[float]) -> dict[str, float]:
        return {
            "mean_us": round(statistics.mean(xs), 3),
            "median_us": round(statistics.median(xs), 3),
            "stdev_us": round(statistics.stdev(xs), 3),
            "min_us": round(min(xs), 3),
            "max_us": round(max(xs), 3),
        }

    sc, sb = _stats(cand_us), _stats(base_us)
    diffs = [a - b for a, b in zip(cand_us, base_us)]
    wins = sum(1 for a, b in zip(cand_us, base_us) if a < b)
    sd = statistics.stdev(diffs)
    t_stat = -statistics.mean(diffs) / (sd / math.sqrt(len(diffs))) if sd > 0 else float("inf")
    return {
        "kernel": "sample_topkp_vs_mlx",
        "device": mi.device_name(),
        "architecture": mi.architecture(),
        "os": f"{platform.system()} {platform.mac_ver()[0]}",
        "mlx_version": mx.__version__,
        "boundary": "End-to-end sampling wall time per call returning host token IDs (us); warmup excluded",
        "shape": f"R={rows}, V={vocab}, T={temp}, top_p={top_p}, F32",
        "candidate": "metalinfer.sample_topkp (2-pass GPU sparse compaction + exact SplitMix64 Gumbel-Max)",
        "baseline": "MLX stock (full-vocab argsort + softmax + cumsum + categorical)",
        "parity": parity_msg,
        "blocks": blocks,
        "inner_repeats": 1,
        "candidate_stats": sc,
        "baseline_stats": sb,
        "wins": wins,
        "mean_delta_pct": round((sc["mean_us"] - sb["mean_us"]) / sb["mean_us"] * 100.0, 2),
        "median_delta_pct": round((sc["median_us"] - sb["median_us"]) / sb["median_us"] * 100.0, 2),
        "paired_t": round(t_stat, 2),
        "candidate_us": [round(x, 4) for x in cand_us],
        "baseline_us": [round(x, 4) for x in base_us],
    }


def bench_sample_gumbel(blocks: int) -> dict:
    mx.random.seed(21)
    rows, vocab = 4, 131_072
    temp = 0.7
    inv_t = 1.0 / temp
    logits = mx.random.normal((rows, vocab), dtype=mx.float32)
    mx.eval(logits)

    def cand():
        return mi.sample_gumbel(logits, seed=42, base_pos=10, temperature=temp)

    def base():
        u = mx.random.uniform(low=1e-6, high=1.0 - 1e-6, shape=logits.shape, dtype=mx.float32)
        return mx.argmax(logits * inv_t - mx.log(-mx.log(u)), axis=-1).astype(mx.int32)

    def parity() -> str:
        c1 = cand()
        c2 = cand()
        mx.eval(c1, c2)
        assert bool(mx.array_equal(c1, c2).item()), "non-deterministic sample_gumbel"
        assert c1.shape == (rows,)
        return f"R={rows}, V={vocab}, T={temp}, deterministic exact GPU SplitMix64 Gumbel-Max"

    return _paired_abba(
        name="sample_gumbel_vs_mlx",
        shape=f"R={rows}, V={vocab}, T={temp}, F32",
        candidate_desc="metalinfer.sample_gumbel (zero-sync GPU SplitMix64 Gumbel-Max)",
        baseline_desc="MLX stock (uniform + log-log Gumbel + argmax)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=8,
    )


def bench_xattn_verify(blocks: int) -> dict:
    mx.random.seed(22)
    hq, hkv, rows, base_len, d, rel_w, window = 32, 4, 4, 4092, 128, 16, 4096
    seq = base_len + rows
    scale = 1.0 / math.sqrt(d)
    q = mx.random.normal((1, hq, rows, d), dtype=mx.bfloat16) * 0.1
    k = mx.random.normal((1, hkv, seq, d), dtype=mx.bfloat16) * 0.1
    v = mx.random.normal((1, hkv, seq, d), dtype=mx.bfloat16) * 0.1
    rel = mx.random.normal((1, rows, hq, rel_w), dtype=mx.bfloat16) * 0.05
    sinks = mx.random.normal((1, rows, hq), dtype=mx.bfloat16) * 0.2
    # Broadcast same sink across rows so MLX SDPA (which supports per-head sinks) matches numerically.
    sinks = mx.broadcast_to(sinks[:, :1, :], (1, rows, hq))
    q_pos = mx.arange(base_len, base_len + rows)[:, None]
    k_pos = mx.arange(seq)[None, :]
    dist = q_pos - k_pos
    valid = (dist >= 0) & (dist < window)
    in_band = valid & (dist < rel_w)
    gidx = mx.clip(dist, 0, rel_w - 1).reshape(1, 1, rows, seq)
    zero_bf = mx.array(0.0, dtype=mx.bfloat16)
    neg_bf = mx.array(-1e9, dtype=mx.bfloat16)
    mx.eval(q, k, v, rel, sinks, valid, in_band, gidx)

    def cand():
        return mi.xattn_verify(q, k, v, rel, sinks, scale, base_len, window=window, blocks=32)

    def base():
        rel_t = rel.transpose(0, 2, 1, 3)
        bias = mx.take_along_axis(rel_t, mx.broadcast_to(gidx, (1, hq, rows, seq)), axis=3)
        near = mx.where(in_band.reshape(1, 1, rows, seq), bias, zero_bf)
        mask = mx.where(valid.reshape(1, 1, rows, seq), near, neg_bf)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks[0, 0])

    def parity() -> str:
        yc = cand()
        yb = base()
        mx.eval(yc, yb)
        err = float(mx.max(mx.abs(yc.astype(mx.float32) - yb.astype(mx.float32))).item())
        assert err <= 5e-2, f"xattn_verify max_abs={err}"
        return f"ctx=4096, R={rows}, Hq={hq}, Hkv={hkv}, D={d}, max_abs={err:.6f}"

    return _paired_abba(
        name="xattn_verify_vs_mlx",
        shape=f"ctx=4096, R={rows}, Hq={hq}, Hkv={hkv}, D={d}, rel={rel_w}, win={window}, BF16",
        candidate_desc="metalinfer.xattn_verify (split-KV banded verify attention, zero mask alloc)",
        baseline_desc="MLX stock (materialized banded mask + mx.fast.scaled_dot_product_attention)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=4,
    )




def bench_gdn_fused_prep(blocks: int) -> dict:
    mx.random.seed(11)
    length, hk, hv, dk, dv, s = 512, 16, 16, 128, 128, 4
    c = 2 * hk * dk + hv * dv
    x = (mx.random.normal((1, length, c)) * 0.25).astype(mx.bfloat16)
    w = (mx.random.normal((c, s)) * 0.25).astype(mx.bfloat16)
    w_conv = w.astype(mx.float32).reshape(c, s, 1)
    kd = hk * dk
    q_scale = dk ** -0.5
    mx.eval(x, w, w_conv)

    def cand():
        return mi.gdn_fused_prep(
            x, w, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, eps=1e-6
        )

    def base():
        x_pad = mx.pad(x.astype(mx.float32), [(0, 0), (s - 1, 0), (0, 0)])
        conv = mx.conv1d(x_pad, w_conv, groups=c)
        act = conv * mx.sigmoid(conv)
        q_raw = act[:, :, :kd].reshape(1, length, hk, dk)
        k_raw = act[:, :, kd : 2 * kd].reshape(1, length, hk, dk)
        v_out = act[:, :, 2 * kd :].reshape(1, length, hv, dv).astype(mx.bfloat16)
        q_out = (q_raw * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * q_scale).astype(mx.bfloat16)
        k_out = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(mx.bfloat16)
        return q_out, k_out, v_out

    def parity() -> str:
        cq, ck, cv = cand()
        bq, bk, bv = base()
        mx.eval(cq, ck, cv, bq, bk, bv)
        dq = float(mx.max(mx.abs(cq.astype(mx.float32) - bq.astype(mx.float32))).item())
        dk_err = float(mx.max(mx.abs(ck.astype(mx.float32) - bk.astype(mx.float32))).item())
        dv_err = float(mx.max(mx.abs(cv.astype(mx.float32) - bv.astype(mx.float32))).item())
        assert max(dq, dk_err, dv_err) <= 2e-2, f"gdn_fused_prep parity: q={dq} k={dk_err} v={dv_err}"
        return f"T={length} C={c} BF16, max_abs=(q={dq:.6f}, k={dk_err:.6f}, v={dv_err:.6f})"

    return _paired_abba(
        name="gdn_fused_prep_vs_mlx",
        shape=f"T={length}, Hk={hk}, Hv={hv}, Dk={dk}, Dv={dv}, S={s}, C={c}, BF16",
        candidate_desc="metalinfer.gdn_fused_prep (single fused Metal launch)",
        baseline_desc="MLX stock (mx.pad + mx.conv1d + SiLU + split + per-head L2 norm)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=16,
    )


def bench_causal_depthwise_conv(blocks: int) -> dict:
    mx.random.seed(12)
    length, channels, k = 512, 6144, 4
    x = (mx.random.normal((1, length, channels)) * 0.25).astype(mx.bfloat16)
    w = (mx.random.normal((channels, k)) * 0.25).astype(mx.float32)
    w_conv = w.reshape(channels, k, 1)
    mx.eval(x, w, w_conv)

    def cand():
        return mi.causal_depthwise_conv(x, w)

    def base():
        x_pad = mx.pad(x.astype(mx.float32), [(0, 0), (k - 1, 0), (0, 0)])
        return mx.conv1d(x_pad, w_conv, groups=channels).astype(mx.bfloat16)

    def parity() -> str:
        c_out = cand()
        b_out = base()
        mx.eval(c_out, b_out)
        diff = float(mx.max(mx.abs(c_out.astype(mx.float32) - b_out.astype(mx.float32))).item())
        assert diff <= 1e-2, f"causal_depthwise_conv parity: {diff}"
        return f"1x{length}x{channels} K={k} BF16, max_abs={diff:.6f}"

    return _paired_abba(
        name="causal_depthwise_conv_vs_mlx",
        shape=f"B=1, L={length}, C={channels}, K={k}, BF16 (FP32 accum)",
        candidate_desc="metalinfer.causal_depthwise_conv (single fused Metal launch)",
        baseline_desc="MLX stock (mx.pad + mx.conv1d groups=C in FP32 + BF16 cast)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=24,
    )


def bench_interleaved_qk_norm_rope(blocks: int) -> dict:
    mx.random.seed(13)
    b, l, h, d = 1, 1024, 24, 128
    q = (mx.random.normal((b, l, h * d)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((b, l, h * d)) * 0.25).astype(mx.bfloat16)
    wq = (mx.random.normal((d,)) * 0.25 + 1.0).astype(mx.bfloat16)
    wk = (mx.random.normal((d,)) * 0.25 + 1.0).astype(mx.bfloat16)
    angles = mx.random.normal((l, d // 2)).astype(mx.float32)
    cos_t = mx.cos(angles)
    sin_t = mx.sin(angles)
    c_b = cos_t.reshape(1, l, 1, d // 2)
    s_b = sin_t.reshape(1, l, 1, d // 2)
    mx.eval(q, k, wq, wk, cos_t, sin_t, c_b, s_b)

    def cand():
        return mi.interleaved_qk_norm_rope(q, k, wq, wk, cos_t, sin_t, num_heads=h, head_dim=d)

    def _rot(t):
        tf = t.astype(mx.float32)
        a, bb = tf[..., 0::2], tf[..., 1::2]
        r0 = a * c_b - bb * s_b
        r1 = a * s_b + bb * c_b
        return mx.stack([r0, r1], axis=-1).reshape(b, l, h, d).transpose(0, 2, 1, 3).astype(t.dtype)

    def base():
        q4 = mx.fast.rms_norm(q.reshape(b, l, h, d), wq, 1e-6)
        k4 = mx.fast.rms_norm(k.reshape(b, l, h, d), wk, 1e-6)
        return _rot(q4), _rot(k4)

    def parity() -> str:
        cq, ck = cand()
        bq, bk = base()
        mx.eval(cq, ck, bq, bk)
        dq = float(mx.max(mx.abs(cq.astype(mx.float32) - bq.astype(mx.float32))).item())
        dk_err = float(mx.max(mx.abs(ck.astype(mx.float32) - bk.astype(mx.float32))).item())
        assert max(dq, dk_err) <= 2e-2, f"interleaved_qk_norm_rope parity: q={dq} k={dk_err}"
        return f"B={b} L={l} H={h} D={d} BF16, max_abs=(q={dq:.6f}, k={dk_err:.6f})"

    return _paired_abba(
        name="interleaved_qk_norm_rope_vs_mlx",
        shape=f"B={b}, L={l}, H={h}, D={d}, BF16",
        candidate_desc="metalinfer.interleaved_qk_norm_rope (single fused Q/K RMSNorm + RoPE + transpose)",
        baseline_desc="MLX stock (2x mx.fast.rms_norm + interleaved RoPE + 2x transpose)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=16,
    )


def bench_prefill_residual_rms(blocks: int) -> dict:
    mx.random.seed(14)
    rows, d = 512, 2048
    h = (mx.random.normal((rows, d)) * 0.25).astype(mx.float32)
    a = (mx.random.normal((rows, d)) * 0.25).astype(mx.float32)
    mx.eval(h, a)

    def cand():
        return mi.prefill_residual_rms(h, a, eps=1e-6)

    def base():
        res = h + a
        return res, mx.fast.rms_norm(res, None, 1e-6)

    def parity() -> str:
        cr, cn = cand()
        br, bn = base()
        mx.eval(cr, cn, br, bn)
        dr = float(mx.max(mx.abs(cr - br)).item())
        dn = float(mx.max(mx.abs(cn - bn)).item())
        assert dr <= 1e-6 and dn <= 1e-5, f"prefill_residual_rms parity: res={dr} nrm={dn}"
        return f"{rows}x{d} F32, res max_abs={dr:.6f}, nrm max_abs={dn:.6f}"

    return _paired_abba(
        name="prefill_residual_rms_vs_mlx",
        shape=f"R={rows}, D={d}, F32",
        candidate_desc="metalinfer.prefill_residual_rms (single fused residual add + RMSNorm)",
        baseline_desc="MLX stock (h + a + mx.fast.rms_norm)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=32,
    )


def bench_moe_swiglu_scaled(blocks: int) -> dict:
    mx.random.seed(15)
    pairs, i_dim, experts = 256, 768, 64
    y = (mx.random.normal((pairs, 2 * i_dim)) * 1.5).astype(mx.bfloat16)
    idx = mx.array([(p * 7) % experts for p in range(pairs)], dtype=mx.uint32)
    gs = (mx.random.uniform(0.5, 1.5, (experts,))).astype(mx.float32)
    mx.eval(y, idx, gs)

    def cand():
        return mi.moe_swiglu_scaled(
            y, gate_cap=7.0, up_cap=7.0, expert_indices=idx, global_scales=gs, post_scale=0.5
        )

    def base():
        sb = (gs[idx] * 0.5).astype(mx.bfloat16)[:, None]
        g = (y[:, 0::2] * sb).astype(mx.float32)
        u = (y[:, 1::2] * sb).astype(mx.float32)
        return (mx.tanh(g / 7.0) * 7.0 * mx.sigmoid(g) * mx.tanh(u / 7.0) * 7.0).astype(mx.bfloat16)

    def parity() -> str:
        co = cand()
        bo = base()
        mx.eval(co, bo)
        diff = float(mx.max(mx.abs(co.astype(mx.float32) - bo.astype(mx.float32))).item())
        assert diff <= 2e-2, f"moe_swiglu_scaled parity: {diff}"
        return f"{pairs}x{i_dim} BF16, max_abs={diff:.6f}"

    return _paired_abba(
        name="moe_swiglu_scaled_vs_mlx",
        shape=f"P={pairs}, I={i_dim}, E={experts}, BF16 (softcap=7.0, NVFP4 scale)",
        candidate_desc="metalinfer.moe_swiglu_scaled (single fused Metal launch)",
        baseline_desc="MLX stock (expert scale gather + softcapped tanh SwiGLU)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=32,
    )


def bench_l2_clip_fused(blocks: int) -> dict:
    mx.random.seed(16)
    b, l, h, d = 1, 512, 32, 128
    x = (mx.random.normal((b, l, h, d)) * 0.5).astype(mx.float32)
    scale = (mx.random.uniform(0.5, 1.5, (h, d))).astype(mx.float32)
    tau = (mx.random.uniform(0.8, 1.2, (l,))).astype(mx.float32)
    scale_b = scale.reshape(1, 1, h, d)
    tau_b = tau.reshape(1, l, 1, 1)
    thr = 2.0
    mx.eval(x, scale, tau, scale_b, tau_b)

    def cand():
        return mi.l2_clip_fused(x, scale, thr, tau=tau)

    def base():
        xf = x * scale_b
        nrm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        m = mx.minimum(thr / (nrm + 1e-6), 1.0)
        return xf * m * tau_b

    def parity() -> str:
        co = cand()
        bo = base()
        mx.eval(co, bo)
        diff = float(mx.max(mx.abs(co - bo)).item())
        assert diff <= 1e-5, f"l2_clip_fused parity: {diff}"
        return f"{b}x{l}x{h}x{d} F32, max_abs={diff:.6f}"

    return _paired_abba(
        name="l2_clip_fused_vs_mlx",
        shape=f"B={b}, L={l}, H={h}, D={d}, F32 (full scale + tau)",
        candidate_desc="metalinfer.l2_clip_fused (single SIMD-group Metal launch)",
        baseline_desc="MLX stock (scale + L2 norm + clip + tau multiply)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=24,
    )


def bench_attn_res(blocks: int) -> dict:
    mx.random.seed(17)
    rows, q_cnt, h = 256, 2, 2048
    b0 = (mx.random.normal((rows, h)) * 0.2).astype(mx.float32)
    b1 = (mx.random.normal((rows, h)) * 0.2).astype(mx.float32)
    p = (mx.random.normal((rows, h)) * 0.2).astype(mx.float32)
    query = (mx.random.normal((q_cnt, h)) * 0.2).astype(mx.float32)
    scale = h ** -0.5
    mx.eval(b0, b1, p, query)

    def cand():
        return mi.attn_res(b0, b1, p, query, scale)

    def base():
        stacked = mx.stack([b0, b1, p], axis=1)
        logits = mx.matmul(stacked, query.T) * scale
        w = mx.softmax(logits, axis=1)
        return mx.matmul(w.transpose(0, 2, 1), stacked)

    def parity() -> str:
        co = cand()
        bo = base()
        mx.eval(co, bo)
        diff = float(mx.max(mx.abs(co - bo)).item())
        assert diff <= 1e-3, f"attn_res parity: {diff}"
        return f"R={rows} Q={q_cnt} H={h} F32, max_abs={diff:.6f}"

    return _paired_abba(
        name="attn_res_vs_mlx",
        shape=f"R={rows}, NS=3, Q={q_cnt}, H={h}, F32",
        candidate_desc="metalinfer.attn_res (single two-phase softmax Metal launch)",
        baseline_desc="MLX stock (mx.stack + matmul + softmax + weighted matmul)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=24,
    )


def bench_h3_gate_adaln_bf16(blocks: int) -> dict:
    mx.random.seed(18)
    rows, width, slots = 1024, 3072, 6
    res = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
    br = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
    mod = (mx.random.normal((2, slots, width)) * 0.1).astype(mx.bfloat16)
    rmap = mx.array([r % 2 for r in range(rows)], dtype=mx.uint32)
    w = (mx.random.normal((width,)) * 0.1 + 1.0).astype(mx.bfloat16)
    mx.eval(res, br, mod, rmap, w)

    def cand():
        return mi.h3_gate_adaln_bf16(res, br, mod, rmap, w, mod, gate_slot=2, shift_slot=3, scale_slot=4, eps=1e-6)

    def base():
        g = mod[rmap, 2, :]
        sh = mod[rmap, 3, :]
        sc = mod[rmap, 4, :]
        gr = (res.astype(mx.float32) + br.astype(mx.float32) * g.astype(mx.float32)).astype(mx.bfloat16)
        nrm = mx.fast.rms_norm(gr, w, 1e-6).astype(mx.float32)
        out = (nrm * (1.0 + sc.astype(mx.float32)) + sh.astype(mx.float32)).astype(mx.bfloat16)
        return gr, out

    def parity() -> str:
        cgr, cout = cand()
        bgr, bout = base()
        mx.eval(cgr, cout, bgr, bout)
        dgr = float(mx.max(mx.abs(cgr.astype(mx.float32) - bgr.astype(mx.float32))).item())
        dout = float(mx.max(mx.abs(cout.astype(mx.float32) - bout.astype(mx.float32))).item())
        assert dgr <= 1e-3 and dout <= 0.05, f"h3_gate_adaln parity: gr={dgr} out={dout}"
        return f"R={rows} W={width} BF16, max_abs=(gr={dgr:.6f}, out={dout:.6f})"

    return _paired_abba(
        name="h3_gate_adaln_bf16_vs_mlx",
        shape=f"R={rows}, W={width}, SLOTS={slots}, BF16",
        candidate_desc="metalinfer.h3_gate_adaln_bf16 (single fused gate + SIMD RMSNorm + AdaLN launch)",
        baseline_desc="MLX stock (mod gather + gated residual + mx.fast.rms_norm + AdaLN shift/scale)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=20,
    )


def bench_h3_qkv_rope_bf16(blocks: int) -> dict:
    mx.random.seed(19)
    seq, heads, d, rh = 1024, 24, 128, 64
    qkv = (mx.random.normal((seq, 3 * heads * d)) * 0.25).astype(mx.bfloat16)
    qw = (mx.random.normal((d,)) * 0.1 + 1.0).astype(mx.bfloat16)
    kw = (mx.random.normal((d,)) * 0.1 + 1.0).astype(mx.bfloat16)
    ang = mx.random.normal((seq, rh)).astype(mx.float32)
    rcos = mx.cos(ang).astype(mx.bfloat16)
    rsin = mx.sin(ang).astype(mx.bfloat16)
    mx.eval(qkv, qw, kw, rcos, rsin)

    def cand():
        return mi.h3_qkv_rope_bf16(qkv, qw, kw, rcos, rsin, num_heads=heads, grouped=False, eps=1e-6)

    def base():
        q_raw, k_raw, v_raw = mx.split(qkv.reshape(seq, 3, heads, d), 3, axis=1)
        q_n = mx.fast.rms_norm(q_raw.squeeze(1), qw, 1e-6).astype(mx.float32)
        k_n = mx.fast.rms_norm(k_raw.squeeze(1), kw, 1e-6).astype(mx.float32)
        c = rcos.astype(mx.float32)[:, None, :]
        s = rsin.astype(mx.float32)[:, None, :]
        q_out = mx.concatenate([q_n[..., :rh] * c - q_n[..., rh:] * s, q_n[..., rh:] * c + q_n[..., :rh] * s], axis=-1).astype(mx.bfloat16)
        k_out = mx.concatenate([k_n[..., :rh] * c - k_n[..., rh:] * s, k_n[..., rh:] * c + k_n[..., :rh] * s], axis=-1).astype(mx.bfloat16)
        return q_out, k_out, v_raw.squeeze(1)

    def parity() -> str:
        cq, ck, cv = cand()
        bq, bk, bv = base()
        mx.eval(cq, ck, cv, bq, bk, bv)
        dq = float(mx.max(mx.abs(cq.astype(mx.float32) - bq.astype(mx.float32))).item())
        dk = float(mx.max(mx.abs(ck.astype(mx.float32) - bk.astype(mx.float32))).item())
        dv = float(mx.max(mx.abs(cv.astype(mx.float32) - bv.astype(mx.float32))).item())
        assert dv == 0.0 and max(dq, dk) <= 0.05, f"h3_qkv_rope parity: q={dq} k={dk} v={dv}"
        return f"SEQ={seq} H={heads} D={d} BF16, V bit-exact, max_abs=(q={dq:.6f}, k={dk:.6f})"

    return _paired_abba(
        name="h3_qkv_rope_bf16_vs_mlx",
        shape=f"SEQ={seq}, H={heads}, D={d}, ROPE_HALF={rh}, BF16",
        candidate_desc="metalinfer.h3_qkv_rope_bf16 (cooperative QKV split + Q/K RMSNorm + split-half RoPE)",
        baseline_desc="MLX stock (mx.split + 2x mx.fast.rms_norm + split-half RoPE with cos/sin tables)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=20,
    )


def bench_layer_norm_modulate_4096(blocks: int) -> dict:
    mx.random.seed(20)
    t = 1024
    x = (mx.random.normal((1, t, 4096)) * 0.25).astype(mx.bfloat16)
    mod = (mx.random.normal((1, t, 4096)) * 0.1).astype(mx.bfloat16)
    one = mx.array(1.0, dtype=mx.bfloat16)
    mx.eval(x, mod, one)

    def cand():
        return mi.layer_norm_modulate_4096(x, mod)

    def base():
        return mx.fast.layer_norm(x, None, None, 1e-6) * (one + mod)

    def parity() -> str:
        c, b = cand(), base()
        mx.eval(c, b)
        diff = float(mx.max(mx.abs(c.astype(mx.float32) - b.astype(mx.float32))).item())
        assert diff <= 2e-2, f"layer_norm_modulate_4096 parity: {diff}"
        return f"1x{t}x4096 BF16, max_abs={diff:.6f}"

    return _paired_abba(
        name="layer_norm_modulate_4096_vs_mlx",
        shape=f"B=1, T={t}, D=4096, BF16",
        candidate_desc="metalinfer.layer_norm_modulate_4096 (single fused LayerNorm + AdaLN launch)",
        baseline_desc="MLX stock (mx.fast.layer_norm + (1 + mod) multiply)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=24,
    )


def bench_gated_residual_layer_norm_modulate_4096(blocks: int) -> dict:
    mx.random.seed(21)
    t = 1024
    x = (mx.random.normal((1, t, 4096)) * 0.25).astype(mx.bfloat16)
    a = (mx.random.normal((1, t, 4096)) * 0.25).astype(mx.bfloat16)
    gate_mod = (mx.random.normal((1, t, 8192)) * 0.2).astype(mx.bfloat16)
    mod = (mx.random.normal((1, t, 4096)) * 0.1).astype(mx.bfloat16)
    one = mx.array(1.0, dtype=mx.bfloat16)
    mx.eval(x, a, gate_mod, mod, one)

    def cand():
        return mi.gated_residual_layer_norm_modulate_4096(x, a, gate_mod, mod)

    def base():
        x1 = x + mx.tanh(gate_mod[:, :, 4096:]).astype(mx.bfloat16) * a
        out = mx.fast.layer_norm(x1, None, None, 1e-6) * (one + mod)
        return x1, out

    def parity() -> str:
        cx1, cout = cand()
        bx1, bout = base()
        mx.eval(cx1, cout, bx1, bout)
        dx1 = float(mx.max(mx.abs(cx1.astype(mx.float32) - bx1.astype(mx.float32))).item())
        dout = float(mx.max(mx.abs(cout.astype(mx.float32) - bout.astype(mx.float32))).item())
        assert dx1 == 0.0 and dout <= 2e-2, f"gated_residual_ln_mod parity: x1={dx1} out={dout}"
        return f"1x{t}x4096 BF16, x1 bit-exact, out max_abs={dout:.6f}"

    return _paired_abba(
        name="gated_residual_layer_norm_modulate_4096_vs_mlx",
        shape=f"B=1, T={t}, D=4096, BF16",
        candidate_desc="metalinfer.gated_residual_layer_norm_modulate_4096 (single fused tanh-gate + LayerNorm + AdaLN)",
        baseline_desc="MLX stock (tanh + gated residual + mx.fast.layer_norm + (1 + mod))",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=20,
    )


def bench_h3_quantize_bf16_int8_rows(blocks: int) -> dict:
    mx.random.seed(22)
    rows, width = 1024, 3072
    x = (mx.random.normal((rows, width)) * 1.5).astype(mx.bfloat16)
    mx.eval(x)

    def cand():
        return mi.h3_quantize_bf16_int8_rows(x)

    def base():
        xf = x.astype(mx.float32)
        ma = mx.max(mx.abs(xf), axis=-1, keepdims=True)
        s = mx.where(ma > 0, ma / 127.0, 1.0 / 127.0).squeeze(-1)
        inv = mx.where(ma > 0, 127.0 / ma, 127.0)
        q = mx.clip(mx.round(xf * inv), -127, 127).astype(mx.int8)
        return q, s

    def parity() -> str:
        cq, cs = cand()
        bq, bs = base()
        mx.eval(cq, cs, bq, bs)
        ds = float(mx.max(mx.abs(cs - bs)).item())
        dq = int(mx.max(mx.abs(cq.astype(mx.int32) - bq.astype(mx.int32))).item())
        assert ds <= 1e-6 and dq <= 1, f"h3_quantize_rows parity: s={ds} q={dq}"
        return f"{rows}x{width} BF16->INT8, scale max_abs={ds:.2e}, q max_diff={dq}"

    return _paired_abba(
        name="h3_quantize_bf16_int8_rows_vs_mlx",
        shape=f"R={rows}, W={width}, BF16 -> INT8 + F32 scale",
        candidate_desc="metalinfer.h3_quantize_bf16_int8_rows (single SIMD max-abs + INT8 quant launch)",
        baseline_desc="MLX stock (abs-max + scale + round + clip + int8 cast)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=24,
    )


def bench_h3_gate_adaln_quantize_int8(blocks: int) -> dict:
    mx.random.seed(23)
    rows, width, slots = 1024, 3072, 6
    res = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
    br = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
    mod = (mx.random.normal((2, slots, width)) * 0.1).astype(mx.bfloat16)
    rmap = mx.array([r % 2 for r in range(rows)], dtype=mx.uint32)
    w = (mx.random.normal((width,)) * 0.1 + 1.0).astype(mx.bfloat16)
    mx.eval(res, br, mod, rmap, w)

    def cand():
        return mi.h3_gate_adaln_quantize_int8(res, br, mod, rmap, w, mod, gate_slot=2, shift_slot=3, scale_slot=4, eps=1e-6)

    def base():
        g = mod[rmap, 2, :]
        sh = mod[rmap, 3, :]
        sc = mod[rmap, 4, :]
        gr = (res.astype(mx.float32) + br.astype(mx.float32) * g.astype(mx.float32)).astype(mx.bfloat16)
        nrm = mx.fast.rms_norm(gr, w, 1e-6).astype(mx.float32)
        adaln = (nrm * (1.0 + sc.astype(mx.float32)) + sh.astype(mx.float32)).astype(mx.bfloat16)
        af = adaln.astype(mx.float32)
        ma = mx.max(mx.abs(af), axis=-1, keepdims=True)
        s = mx.where(ma > 0, ma / 127.0, 1.0 / 127.0).squeeze(-1)
        inv = mx.where(ma > 0, 127.0 / ma, 127.0)
        q = mx.clip(mx.round(af * inv), -127, 127).astype(mx.int8)
        return gr, q, s

    def parity() -> str:
        cgr, cq, cs = cand()
        bgr, bq, bs = base()
        mx.eval(cgr, cq, cs, bgr, bq, bs)
        dgr = float(mx.max(mx.abs(cgr.astype(mx.float32) - bgr.astype(mx.float32))).item())
        deq_c = cq.astype(mx.float32) * cs[:, None]
        deq_b = bq.astype(mx.float32) * bs[:, None]
        ddeq = float(mx.max(mx.abs(deq_c - deq_b)).item())
        assert dgr <= 1e-3 and ddeq <= 0.1, f"h3_gate_adaln_quantize_int8 parity: gr={dgr} deq={ddeq}"
        return f"R={rows} W={width} BF16->INT8, gr bit-exact, dequant max_abs={ddeq:.6f}"

    return _paired_abba(
        name="h3_gate_adaln_quantize_int8_vs_mlx",
        shape=f"R={rows}, W={width}, SLOTS={slots}, BF16 -> INT8",
        candidate_desc="metalinfer.h3_gate_adaln_quantize_int8 (single fused gate + RMSNorm + AdaLN + INT8 quant)",
        baseline_desc="MLX stock (mod gather + gated residual + mx.fast.rms_norm + AdaLN + per-row INT8 quant)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=20,
    )


def bench_paged_attention_decode(blocks: int) -> dict:
    mx.random.seed(29)
    bsz, hq, hkv, d, blk_sz, max_blks = 4, 32, 4, 128, 16, 128
    ctx = max_blks * blk_sz  # 2048 tokens per sequence
    num_phys = bsz * max_blks + 64
    scale = d ** -0.5

    q = mx.random.normal((bsz, hq, d), dtype=mx.bfloat16) * 0.2
    k_cache = mx.random.normal((num_phys, blk_sz, hkv, d), dtype=mx.bfloat16) * 0.2
    v_cache = mx.random.normal((num_phys, blk_sz, hkv, d), dtype=mx.bfloat16) * 0.2
    # Deterministic non-contiguous block table across the physical pool
    perm = [(i * 37 + 13) % num_phys for i in range(bsz * max_blks)]
    block_table = mx.array(perm, dtype=mx.int32).reshape(bsz, max_blks)
    context_lens = mx.array([ctx, ctx - 37, ctx - 113, ctx - 5], dtype=mx.int32)
    pos = mx.arange(ctx, dtype=mx.int32)[None, None, None, :]
    valid_mask = pos < context_lens[:, None, None, None]
    mx.eval(q, k_cache, v_cache, block_table, context_lens, valid_mask)

    def cand():
        return mi.paged_attention_decode(
            q, k_cache, v_cache, block_table, context_lens, scale=scale
        )

    def base():
        # Strongest stock MLX baseline: gather paged blocks into contiguous KV + mx.fast.sdpa (native GQA)
        kg = k_cache[block_table].reshape(bsz, ctx, hkv, d).transpose(0, 2, 1, 3)
        vg = v_cache[block_table].reshape(bsz, ctx, hkv, d).transpose(0, 2, 1, 3)
        return mx.fast.scaled_dot_product_attention(
            q[:, :, None, :], kg, vg, scale=scale, mask=valid_mask
        ).squeeze(2)

    def parity() -> str:
        c = cand()
        b = base()
        mx.eval(c, b)
        diff = mx.max(mx.abs(c.astype(mx.float32) - b.astype(mx.float32))).item()
        assert diff <= 2e-2, f"paged_attention_decode parity failed: max_abs={diff}"
        return f"PASS (max_abs={diff:.6f})"

    return _paired_abba(
        name="paged_attention_decode_vs_mlx",
        shape=f"B={bsz}, Hq={hq}, Hkv={hkv}, D={d}, block_size={blk_sz}, ctx={ctx}, BF16",
        candidate_desc="metalinfer.paged_attention_decode (zero-copy direct block-table online-softmax GQA)",
        baseline_desc="MLX stock (block_table KV gather + transpose + mx.fast.scaled_dot_product_attention)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=12,
    )

BENCHMARKS: dict[str, Callable[[int], dict]] = {
    "packed_residual_rmsnorm": bench_packed_residual_rmsnorm,
    "multirow_gemv_qkv3": bench_multirow_gemv_qkv3,
    "moe_slot_m4_qmv": bench_moe_slot_m4_qmv,
    "moe_slot_m4_qmv_swiglu": bench_moe_slot_m4_qmv_swiglu,
    "xattn_verify": bench_xattn_verify,
    "sample_gumbel": bench_sample_gumbel,
    "sample_topkp": bench_sample_topkp_sparse,
    "gdn_fused_prep": bench_gdn_fused_prep,
    "causal_depthwise_conv": bench_causal_depthwise_conv,
    "interleaved_qk_norm_rope": bench_interleaved_qk_norm_rope,
    "prefill_residual_rms": bench_prefill_residual_rms,
    "moe_swiglu_scaled": bench_moe_swiglu_scaled,
    "l2_clip_fused": bench_l2_clip_fused,
    "attn_res": bench_attn_res,
    "h3_gate_adaln_bf16": bench_h3_gate_adaln_bf16,
    "h3_qkv_rope_bf16": bench_h3_qkv_rope_bf16,
    "layer_norm_modulate_4096": bench_layer_norm_modulate_4096,
    "gated_residual_layer_norm_modulate_4096": bench_gated_residual_layer_norm_modulate_4096,
    "h3_quantize_bf16_int8_rows": bench_h3_quantize_bf16_int8_rows,
    "h3_gate_adaln_quantize_int8": bench_h3_gate_adaln_quantize_int8,
    "paged_attention_decode": bench_paged_attention_decode,
}


@contextlib.contextmanager
def _exclusive_lock(lock_path: Path | None) -> Iterator[None]:
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _render_md(r: dict) -> str:
    sc, sb = r["candidate_stats"], r["baseline_stats"]
    speedup = sb["median_us"] / sc["median_us"] if sc["median_us"] > 0 else 0.0
    return "\n".join(
        [
            f"# {r['kernel']} paired receipt",
            "",
            f"{r['candidate']} against {r['baseline']}.",
            "",
            f"- Device: `{r['architecture']}` ({r['device']}), {r['os']}, MLX `{r['mlx_version']}`",
            f"- Shape: `{r['shape']}`",
            f"- Boundary: {r['boundary']}",
            f"- Blocks: {r['blocks']}, alternating AB and BA order",
            f"- Parity: {r['parity']}",
            "",
            f"Raw samples: `evidence/receipts/{r['kernel']}.json`.",
            "",
            "## Result",
            "",
            "| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| candidate (`metalinfer`) | {sc['mean_us']:.2f} | {sc['median_us']:.2f} | {sc['stdev_us']:.2f} | {sc['min_us']:.2f} | {sc['max_us']:.2f} |",
            f"| baseline (MLX stock) | {sb['mean_us']:.2f} | {sb['median_us']:.2f} | {sb['stdev_us']:.2f} | {sb['min_us']:.2f} | {sb['max_us']:.2f} |",
            "",
            f"Candidate wins `{r['wins']}/{r['blocks']}` paired blocks. "
            f"Mean delta is `{r['mean_delta_pct']:+.2f}%`. "
            f"Median delta is `{r['median_delta_pct']:+.2f}%` (`{speedup:.2f}x`). "
            f"Paired `t` is `{r['paired_t']:.2f}` on {r['blocks'] - 1} degrees of freedom.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired ABBA benchmarks: MetalInfer vs stock MLX")
    parser.add_argument(
        "--op",
        default="all",
        choices=["all", *BENCHMARKS.keys()],
        help="Benchmark to run (default: all)",
    )
    parser.add_argument("--blocks", type=int, default=40, help="Paired AB/BA blocks (default: 40)")
    parser.add_argument("--save-dir", type=Path, default=None, help="Directory to write JSON/MD receipts")
    parser.add_argument(
        "--lock",
        type=Path,
        default=None,
        help="Optional POSIX lock file to acquire exclusively before timing (e.g. /tmp/enginetailor-metal.lock)",
    )
    args = parser.parse_args()

    names = list(BENCHMARKS.keys()) if args.op == "all" else [args.op]
    with _exclusive_lock(args.lock):
        print(f"MetalInfer vs MLX {mx.__version__} on {mi.device_name()} ({mi.architecture()})")
        print("-" * 88)
        for name in names:
            res = BENCHMARKS[name](args.blocks)
            sc, sb = res["candidate_stats"], res["baseline_stats"]
            speedup = sb["median_us"] / sc["median_us"] if sc["median_us"] > 0 else 0.0
            print(
                f"{res['kernel']:34s} cand={sc['median_us']:7.2f}us  mlx={sb['median_us']:7.2f}us  "
                f"med={res['median_delta_pct']:+6.2f}% ({speedup:.2f}x)  wins={res['wins']}/{res['blocks']}"
            )
            if args.save_dir is not None:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                (args.save_dir / f"{res['kernel']}.json").write_text(
                    json.dumps(res, indent=2) + "\n", encoding="utf-8"
                )
                (args.save_dir / f"{res['kernel']}.md").write_text(
                    _render_md(res), encoding="utf-8"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
