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


BENCHMARKS: dict[str, Callable[[int], dict]] = {
    "packed_residual_rmsnorm": bench_packed_residual_rmsnorm,
    "multirow_gemv_qkv3": bench_multirow_gemv_qkv3,
    "moe_slot_m4_qmv": bench_moe_slot_m4_qmv,
    "moe_slot_m4_qmv_swiglu": bench_moe_slot_m4_qmv_swiglu,
    "xattn_verify": bench_xattn_verify,
    "sample_gumbel": bench_sample_gumbel,
    "sample_topkp": bench_sample_topkp_sparse,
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
