"""Offline, shape-specific MLX comparisons. Profiles never override dispatch."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
from itertools import cycle
import json
import math
from pathlib import Path
import mlx.core as mx

from . import _sampling as sampling, bench, device, ops
from ._measurement import checked_run, metal_locks, source_digest


def _sampling(blocks: int, *, sparse: bool) -> dict:
    mx.random.seed(13)
    rows, vocab = 4, 131072 if sparse else 16384
    x = mx.random.normal((rows, vocab))
    if sparse:
        x = x * 1.2 - 12
        x[:, :6] += mx.array([18., 17.5, 16.8, 16.2, 15.5, 14.9])
    mx.eval(x)
    k = None if sparse else 40
    args = (x, 42, 100, 0.7, k, 0.95)
    mode = "sparse" if sparse else "dense"

    def gpu():
        return ops.sample_topkp_gpu(*args).tolist()

    def host():
        return ops.sample_topkp(*args)

    def parity():
        ids = host()
        if gpu() != ids or gpu() != ids:
            raise ValueError("sampling implementations disagree")
        return f"Exact token match with seed=42, position=100: {ids}"

    return bench._paired_abba(
        f"sampling_{mode}", f"{mode}, R={rows}, V={vocab}, T=0.7, top_k={k}, top_p=0.95, F32",
        "sample_topkp_gpu + tolist", "sample_topkp", gpu, host, parity,
        blocks=blocks, inner=1, host_results=True,
    )


def _auto_head(blocks: int, *, vocab: int, k: int, p: float, temperature: float, mode: str) -> dict:
    mx.random.seed(142)
    width, depth = 1024, 4
    weight = mx.random.normal((vocab, width), dtype=mx.bfloat16) * (width ** -0.5)
    hidden = mx.random.normal((depth, width), dtype=mx.bfloat16)
    mx.eval(hidden, weight)

    def project(i):
        return (hidden[i:i + 1] @ weight.T).astype(mx.float32)

    def sample(i, selection):
        return ops.sample_topkp_gpu(project(i), 42, 100 + i, temperature, k, p, selection=selection)

    def arm(selection):
        indices = cycle(range(depth))
        return lambda: sample(next(indices), selection)

    def parity():
        tokens = []
        for i in range(depth):
            token = ops.sample_topkp(project(i), 42, 100 + i, temperature, k, p)[0]
            if any(sample(i, s).item() != token for s in ("auto", mode, "full")):
                raise ValueError(f"sampling disagrees with reference at position {100 + i}")
            tokens.append(token)
        return f"Exact IDs against sample_topkp, full and {mode}, seed 42, positions 100..103, {tokens}"

    return bench._paired_abba(
        "auto_projection_sampling",
        f"Synthetic BF16, seed 142, V={vocab}, H={width}, four input rows, FP32 logits, k={k}, p={p}, T={temperature}",
        f"MLX BF16 GEMV + sample_topkp_gpu auto ({mode})", "MLX BF16 GEMV + sample_topkp_gpu full",
        arm("auto"), arm("full"), parity, blocks=blocks, inner=depth, warmup=2 * depth,
    )


def _topk(blocks: int, rows: int, vocab: int, p: float, *, group: str, k: int = 40) -> dict:
    mx.random.seed(14)
    x = mx.random.normal((rows, vocab))
    mx.eval(x)
    args = (x, 42, 100, 0.7, k, p)

    candidate, baseline = {
        "topk": ("blocked", "full"),
        "merge": ("fused", "blocked"),
        "mass": ("parallel", "fused"),
        "adaptive": ("parallel" if p < 1.0 else "fused", "full"),
    }[group]

    def parity():
        expected = mx.argsort(-x)[:, :k]
        if not mx.array_equal(sampling._block_topk(x, k), expected).item():
            raise ValueError("block top-k changed candidate order")
        if group != "topk" and not mx.array_equal(sampling._merged_topk(x, k), expected).item():
            raise ValueError("fused merge changed candidate order")
        tokens = ops.sample_topkp(*args)
        for mode in {candidate, baseline, "full", "auto"}:
            if tokens != ops.sample_topkp_gpu(*args, selection=mode).tolist():
                raise ValueError(f"{mode} sampling disagrees with reference")
        return f"Exact ordered top {k} and sampled IDs, seed=42, position=100: {tokens}"

    return bench._paired_abba(
        f"{group}_r{rows}_v{vocab}_k{k}_p{p}",
        f"normal (seed 14), R={rows}, V={vocab}, T=0.7, top_k={k}, top_p={p}, F32",
        f"sample_topkp_gpu {candidate}", f"sample_topkp_gpu {baseline}",
        partial(ops.sample_topkp_gpu, *args, selection=candidate),
        partial(ops.sample_topkp_gpu, *args, selection=baseline), parity,
        blocks=blocks, inner=32 if group == "adaptive" else 8,
    )


_SCORE_TYPES = {"bf16": mx.bfloat16, "f16": mx.float16, "f32": mx.float32}


def _nucleus(blocks: int, *, rows: int, vocab: int, dtype: str, p: float, temperature: float, pattern: str) -> dict:
    mx.random.seed(14)
    x = mx.random.normal((rows, vocab))
    if pattern == "peaked":
        x[:, :4] += mx.array([24., 23., 22., 21.])
    x = x.astype(_SCORE_TYPES[dtype])
    mx.eval(x)

    def sample(mode, seed=42):
        return ops.sample_topkp_gpu(x, seed, 100, temperature, None, p, selection=mode)

    def parity():
        f = x.astype(mx.float32)
        params = mx.array([1.0 / temperature, p])
        if not mx.array_equal(sampling._radix_order(x), mx.argsort(-f, axis=-1)).item():
            raise ValueError("radix order differs from the full sort")
        if not mx.array_equal(sampling._topkp_stats(x, params), sampling._topkp_stats(f, params)).item():
            raise ValueError("radix normalization differs from the full sort")
        for seed in range(32, 64):
            if not mx.array_equal(sample("radix", seed), sample("full", seed)).item():
                raise ValueError(f"nucleus ID differs at seed {seed}")
        return "Exact sorted IDs, FP32 maximum and denominator, and sampled IDs for seeds 32 through 63"

    return bench._paired_abba(
        f"nucleus_r{rows}_v{vocab}_{dtype}_p{p}_t{temperature}_{pattern}",
        f"{pattern} (seed 14), R={rows}, V={vocab}, {dtype}, T={temperature}, top_p={p}, seed=42, position=100",
        "sample_topkp_gpu radix", "sample_topkp_gpu full",
        partial(sample, "radix"), partial(sample, "full"), parity, blocks=blocks, inner=32,
    )


def _moe(blocks: int) -> dict:
    mx.random.seed(122)
    rows, experts, top_k, d, hidden = 6, 16, 4, 512, 256

    def quantize(shape):
        data = (0.1 * mx.random.normal(shape)).astype(mx.bfloat16)
        return mx.quantize(data, group_size=16, bits=4, mode="nvfp4")

    x = (0.1 * mx.random.normal((rows, d))).astype(mx.bfloat16)
    idx = mx.array([[(i + j) % 8 for j in range(top_k)] for i in range(rows)], mx.uint32)
    gate, gs = quantize((experts, 2 * hidden, d))
    down, ds = quantize((experts, d, hidden))
    mx.eval(x, gate, gs, down, ds, idx)

    def shared():
        return ops.moe_m4_swiglu_down(x, gate, gs, down, ds, idx)

    def separate():
        act = ops.moe_slot_m4_qmv_swiglu(x, gate, gs, idx, experts, top_k)
        return ops.moe_slot_m4_qmv(act, down, ds, idx, experts, top_k)

    def parity():
        if not mx.array_equal(shared(), separate()).item():
            raise ValueError("shared MoE plan changed the projection")
        return "Bit-identical per-expert projections"

    return bench._paired_abba(
        "moe_m4_swiglu_down", "R=6, E=16, top_k=4, K=512, hidden=256, NVFP4 g16, BF16",
        "moe_m4_swiglu_down", "two independent M=4 plans", shared, separate, parity,
        blocks=blocks, inner=12,
    )


def _single_case(op, case):
    if op == "nucleus":
        if len(case) != 6:
            raise ValueError("expected --case ROWS VOCAB DTYPE P TEMPERATURE PATTERN")
        rows, vocab = map(int, case[:2])
        dtype, pattern = case[2], case[5]
        p, temperature = map(float, case[3:5])
        if (rows < 1 or not 4 <= vocab <= 262144 or dtype not in _SCORE_TYPES
                or not 0 < p < 1 or not math.isfinite(temperature) or temperature <= 0
                or pattern not in ("normal", "peaked")):
            raise ValueError("expected rows >= 1, 4..262144 logits, bf16, f16 or f32, 0 < p < 1, "
                             "positive finite temperature, normal or peaked")
        return partial(_nucleus, rows=rows, vocab=vocab, dtype=dtype, p=p, temperature=temperature, pattern=pattern)
    if op in ("paged", "paged-mlx"):
        if len(case) != 6:
            raise ValueError("expected --case B HQ HKV D CAPACITY SPLITS")
        b, hq, hkv, d, ctx, splits = values = tuple(map(int, case))
        if (min(values) < 1 or hq % hkv or d % 32 or d > 512 or ctx % 16
                or not 2 <= splits <= 256):
            raise ValueError("expected positive dimensions, HQ divisible by HKV, D a multiple of 32 "
                             "up to 512, capacity a multiple of 16 and 2 to 256 splits")
        return partial(bench.bench_paged_attention_decode, case=values, single=op == "paged")
    if op not in ("topk", "merge", "mass", "adaptive") or len(case) != 4:
        raise ValueError("expected --op topk, merge, mass or adaptive with --case ROWS VOCAB K P")
    rows, vocab, k = map(int, case[:3])
    p = float(case[3])
    if rows < 1 or vocab <= 2048 or not 1 < k < 2048 or not 0 < p <= 1:
        raise ValueError("expected rows >= 1, vocab > 2048, 1 < k < 2048 and 0 < p <= 1")
    if op in ("merge", "mass", "adaptive") and not sampling._can_merge_topk(vocab, k):
        raise ValueError("merge requires k <= 64 and ceil(vocab / 2048) * k <= 8192")
    if op == "adaptive" and vocab > 262144:
        raise ValueError("adaptive requires vocab <= 262144")
    if op == "mass" and (p == 1.0 or vocab > 262144):
        raise ValueError("parallel mass requires p < 1 and vocab <= 262144")
    return partial(_topk, rows=rows, vocab=vocab, k=k, p=p, group=op)


def run(op: str, lock: str, save_dir: str, *, case=None) -> int:
    if not __debug__:
        print("Tuning requires Python assertions for the stock parity checks")
        return 1
    cases = [
        ("sampling", lambda n: _sampling(n, sparse=False)),
        ("sampling", lambda n: _sampling(n, sparse=True)),
        *((group, partial(_topk, rows=r, vocab=v, p=p, group=group))
          for group in ("topk", "merge", "mass")
          for p in (0.95, 1.0) for r, v in ((4, 16384), (1, 131072), (4, 131072))
          if group != "mass" or p < 1),
        *((group, partial(_topk, rows=1, vocab=v, k=20, p=0.95, group=group))
          for group in ("topk", "merge", "mass") for v in device._PARALLEL_VOCABS),
        *((group, partial(bench.bench_paged_attention_decode, case=values, single=group == "paged"))
          for group in ("paged", "paged-mlx")
          for values in ((1, 8, 2, 256, 8192, 32), (1, 16, 8, 128, 8192, 16),
                         (1, 48, 8, 128, 8192, 16), (4, 32, 4, 128, 2048, 8))),
        *(("adaptive", partial(_topk, rows=1, vocab=v, k=k, p=p, group="adaptive"))
          for v in (130560, 151936, 248320) for k, p in ((20, 1.0), (40, 0.95), (64, 0.95))),
        *(("nucleus", partial(_nucleus, rows=1, vocab=151936, dtype=d, p=0.95, temperature=1.0, pattern=pattern))
          for d in _SCORE_TYPES for pattern in ("normal", "peaked")),
        ("moe", _moe),
        ("packed", bench.bench_packed_residual_rmsnorm),
        ("prefill", bench.bench_prefill_residual_rms),
    ]
    if case is None and op in ("all", "auto"):
        head = dict(vocab=151936, k=40, p=0.95, temperature=0.7)
        mode = sampling._topk_selection(rows=1, dtype=mx.float32, **head)
        if mode != "full":
            cases.append(("auto", partial(_auto_head, mode=mode, **head)))
        b, hq, hkv, d, length = 1, 48, 8, 128, 8192
        splits = device.paged_splits((b, hq, d), (1, 16, hkv, d), length // 16, mx.__version__)
        if splits > 1:
            layout = b, hq, hkv, d, length, splits
            cases.append(("auto", partial(bench.bench_paged_attention_decode, case=layout, single=True, auto=True)))
        if op == "auto" and mode == "full" and splits == 1:
            print("No distinct automatic path for these shapes on this device and MLX version")
            return 1
    results = []
    try:
        if case is not None:
            cases = [(op, _single_case(op, case))]
        with metal_locks(lock) as locks:
            revision = source_digest()
            for group, measure in cases:
                if op in ("all", group):
                    results.append(checked_run(partial(measure, 40), revision))
    except (RuntimeError, OSError, ValueError, AssertionError) as exc:
        print(f"Discarded tuning run · {exc}")
        return 1

    destination = Path(save_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    profile = destination / f"{op}-{stamp}.json"
    profile.write_text(json.dumps({
        "schema": "metalinfer-tune.v1", "source_sha256": revision, "locks": locks,
        "measured_utc": datetime.now(timezone.utc).isoformat(), "results": results,
    }, indent=2, allow_nan=False) + "\n")
    for r in results:
        choice = r["recommendation"]
        label = r[choice] if choice != "inconclusive" else choice
        print(f"{r['kernel']} · {r['candidate_stats']['median_us']:.2f} vs "
              f"{r['baseline_stats']['median_us']:.2f} us · {r['wins']}/{r['blocks']} candidate wins · "
              f"{label}")
    print(profile)
    return 0
