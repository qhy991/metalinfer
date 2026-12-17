"""Deterministic GPU sampling, stable filtering and the host reference."""
from __future__ import annotations

from functools import lru_cache
import heapq
import math
import struct
from typing import Optional

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source, read_include
from ._nucleus import _radix_order, _sample_nucleus
from ._validation import check_sampling
from .device import architecture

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
    # The highest 24-bit mantissa rounds up to 1.0 in FP32.
    return math.inf if u == 1.0 else _f32(-math.log(-math.log(u)))


def sample_gumbel(
    logits: mx.array,
    seed: int,
    base_pos: int = 0,
    temperature: float = 1.0,
) -> mx.array:
    """Zero-sync GPU SplitMix64 Gumbel-Max sampling for multi-row ``logits`` ``[R, V]``.

    Returns ``[R]`` ``int32`` token IDs lazily on GPU.
    """
    check_sampling(logits, temperature)
    squeeze = logits.ndim == 1
    l2 = logits.reshape(1, -1) if squeeze else logits
    if l2.dtype not in (mx.float32, mx.float16, mx.bfloat16):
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


def _check_topkp(logits, temperature, top_k, top_p):
    check_sampling(logits, temperature)
    if top_k is not None and (not isinstance(top_k, int) or top_k <= 0):
        raise ValueError("top_k must be a positive integer or None")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")


def _topkp_stats(l2, params_f):
    rows, vocab = l2.shape
    k_stats = compile_kernel(
        name="metalinfer_sample_topkp_stats",
        input_names=("x", "params_f"),
        output_names=("stats",),
        source=read_gpu_source("sample_topkp_stats.metal"),
        header=read_include("topk_mass.h"),
    )
    return k_stats(
        inputs=[l2, params_f],
        template=[("N", vocab), ("TG", _TOPKP_TG)],
        grid=(_TOPKP_TG, rows, 1),
        threadgroup=(_TOPKP_TG, 1, 1),
        output_shapes=[(rows * 2,)],
        output_dtypes=[mx.float32],
    )[0]


# See topk-{mass,ocr,adaptive}-g17d.json and nucleus-g17d.json.
_PARALLEL_VOCABS = (130560, 151936, 201024, 248100, 248320)
_RADIX_SETTINGS = ((0.95, 1.0), (0.95, 0.6), (0.9, 0.7))


def _topk_selection(rows: int, vocab: int, k: Optional[int], p: float, dtype,
                    *, temperature: float = 1.0) -> str:
    if architecture() != "applegpu_g17d":
        return "full"
    if (k is None and rows == 1 and vocab in _PARALLEL_VOCABS
            and (p, temperature) in _RADIX_SETTINGS
            and dtype in (mx.bfloat16, mx.float16, mx.float32) and mx.__version__ == "0.32.5"):
        return "radix"
    # See evidence/receipts/topk{,-merge,-mass}-g17d.json.
    if dtype != mx.float32:
        return "full"
    if k == 40 and p in (0.95, 1.0) and (rows, vocab) in ((4, 16384), (1, 131072), (4, 131072)):
        if p == 0.95 and vocab == 131072 and mx.__version__ == "0.32.5":
            return "parallel"
        return "fused"
    if (rows == 1 and vocab in _PARALLEL_VOCABS and mx.__version__ == "0.32.5"
            and k in (20, 40, 50, 64) and p in (0.9, 0.95, 1.0)):
        return "parallel" if p < 1.0 else "fused"
    if rows == 1 and k == 20 and p == 0.95 and vocab in (151936, 201024, 248320):
        return "fused"
    return "full"


def _can_merge_topk(vocab: int, k: int) -> bool:
    return vocab > 2048 and 1 < k <= 64 and ((vocab + 2047) // 2048) * k <= 256 * 32


def _topk_candidates(x: mx.array, k: int, params=None):
    """Negative scores and token IDs in token order per 2048-logit block."""
    rows, vocab = x.shape
    blocks = (vocab + 2047) // 2048
    parallel = params is not None
    name = "metalinfer_sample_topk_blocks"
    kernel = compile_kernel(
        name + ("_mass" if parallel else ""),
        ("x", "params_f") if parallel else ("x",),
        ("scores", "ids", "partials") if parallel else ("scores", "ids"),
        read_gpu_source("sample_topk_blocks.metal"),
        header=read_include("topk_radix.h") + ("\n" + read_include("topk_mass.h") if parallel else ""),
    )
    return kernel(
        inputs=[x, params] if parallel else [x], template=[("N", vocab), ("K", k)],
        grid=(blocks * 256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, blocks * k)] * 2 + ([(rows, blocks * 8, 2)] if parallel else []),
        output_dtypes=[mx.float32, mx.uint32] + ([mx.float32] if parallel else []),
    )


def _block_topk(x: mx.array, k: int) -> mx.array:
    """Stable descending top-k IDs for FP32 rows, 1 <= k <= min(2048, vocab)."""
    scores, ids = _topk_candidates(x, k)
    # A discarded token already has k predecessors within its block.
    # Stable merging keeps tied IDs ascending and tail padding last.
    ranks = mx.argsort(scores, axis=-1)[:, :k]
    return mx.take_along_axis(ids, ranks, axis=-1)


@lru_cache(maxsize=2)
def _topkp_selector(parallel):
    return compile_kernel(
        "metalinfer_sample_topkp_select" + ("_mass" if parallel else ""),
        ("x", "order", "stats", "params_f", "meta_u") + (("logits",) if parallel else ()),
        ("out",),
        read_gpu_source("sample_topkp_select.metal"),
        header=read_include("gumbel_splitmix64.h") + "\n" + read_include("topk_radix.h")
               + ("\n" + read_include("topk_mass.h") if parallel else ""),
    )


def _select_topkp(values, order, stats, params, meta, k, *, merge, return_order=False, logits=None):
    rows, width = values.shape
    threads = 256 if merge else 32
    parallel = logits is not None
    return _topkp_selector(parallel)(
        inputs=[values, order, stats, params, meta] + ([logits] if parallel else []),
        template=[("N", width), ("K", k), ("MERGE", merge), ("RETURN_ORDER", return_order)]
                 + ([("V", logits.shape[1])] if parallel else []),
        grid=(threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, k) if return_order else (rows,)],
        output_dtypes=[mx.int32],
    )[0]


def _merged_topk(x, k):
    """Expose the fused kernel's ordered prefix for correctness checks."""
    if not _can_merge_topk(x.shape[1], k):
        raise ValueError("unsupported fused top-k shape")
    scores, ids = _topk_candidates(x, k)
    dummy = mx.zeros((2,), mx.float32)
    return _select_topkp(scores, ids, dummy, dummy, mx.zeros((3,), mx.uint32),
                         k, merge=True, return_order=True)


@mx.compile
def _radix_sample(x, params, meta):
    # Leave the denominator independent so MLX can overlap it with sorting.
    return _sample_nucleus(x, _radix_order(x), _topkp_stats(x, params), params, meta)


def sample_topkp_gpu(
    logits: mx.array,
    seed: int,
    base_pos: int = 0,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    *,
    selection: str = "auto",
) -> mx.array:
    """Lazy int32 token IDs on Metal, scalar for [V] and [R] for [R, V].

    Stable ordering breaks logit ties by token ID. Top-p uses full-row mass
    before truncation to k. The FP32 prefix can round differently from the
    Python sampler near a cutoff. No host readback or CPU fallback.

    selection="auto" uses the qualified path for the input shape. "full" forces
    the stable sort. "blocked" opts in for vocab > 2048 and 1 < k < 2048.
    "fused" also merges in the sampler for k <= 64 and at most 8192 block
    candidates, falling back to "blocked" outside that range. "parallel"
    also accumulates block mass for p < 1 and vocab <= 262144, with a
    full-row reduction for prefixes close to the cutoff. "radix" uses a
    stable byte sort and parallel sampling for uncapped top-p on BF16,
    FP16 or FP32 rows up to 262144 scores. Other shapes use the full sort.
    Unfiltered sampling and k=1 always use their dedicated paths.
    """
    _check_topkp(logits, temperature, top_k, top_p)
    if selection not in ("auto", "full", "blocked", "fused", "parallel", "radix"):
        raise ValueError("selection must be auto, full, blocked, fused, parallel or radix")
    if top_k is None and top_p == 1.0:
        return sample_gumbel(logits, seed, base_pos, temperature)
    squeeze = logits.ndim == 1
    raw = logits[None] if squeeze else logits
    rows, vocab = raw.shape
    k = min(top_k or vocab, vocab)
    if selection == "auto":
        selection = _topk_selection(rows, vocab, top_k, top_p, logits.dtype, temperature=temperature)
    merge = selection in ("fused", "parallel") and _can_merge_topk(vocab, k)
    parallel = merge and selection == "parallel" and top_p < 1.0 and vocab <= 262144
    if k == 1:
        x = raw.astype(mx.float32)
        ids = mx.argmax(mx.where(mx.isfinite(x), x, -mx.inf), axis=-1).astype(mx.int32)
        return ids[0] if squeeze else ids
    params = mx.array([1.0 / temperature, top_p], dtype=mx.float32)
    meta = mx.array([seed & 0xffffffff, (seed >> 32) & 0xffffffff,
                     base_pos & 0xffffffff], dtype=mx.uint32)
    if selection == "radix":
        if top_k is None and raw.dtype in (mx.bfloat16, mx.float16, mx.float32) and vocab <= 262144:
            ids = _radix_sample(raw, params, meta)
            return ids[0] if squeeze else ids
        selection = "full"
    x = raw.astype(mx.float32)
    if parallel:
        values, order, stats = _topk_candidates(x, k, params)
    elif merge:
        values, order = _topk_candidates(x, k)
    elif selection != "full" and 1 < k < 2048 and vocab > 2048:
        values, order = x, _block_topk(x, k)
    else:
        x = mx.where(mx.isfinite(x), x, -mx.inf)
        # argpartition does not preserve token order at a tied cutoff.
        values, order = x, mx.argsort(-x, axis=-1)
    if not parallel:
        # For p=1 the shader skips stats, so reuse the parameter binding.
        stats = _topkp_stats(x, params) if top_p < 1.0 else params
    ids = _select_topkp(values, order, stats, params, meta, k, merge=merge, logits=x if parallel else None)
    return ids[0] if squeeze else ids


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
    _check_topkp(logits, temperature, top_k, top_p)
    l2 = logits.reshape(1, -1) if logits.ndim == 1 else logits
    if top_k is None and top_p == 1.0:
        toks = sample_gumbel(l2, seed=seed, base_pos=base_pos, temperature=temperature)
        mx.eval(toks)
        return [int(v) for v in toks.tolist()]

    if l2.dtype != mx.float32:
        l2 = l2.astype(mx.float32)
    rows, vocab = int(l2.shape[0]), int(l2.shape[1])
    inv_temp = _f32(1.0 / float(temperature))
    params_f = mx.array([inv_temp, 14.0 * float(temperature)], dtype=mx.float32)

    k_col = compile_kernel(
        name="metalinfer_sample_topkp_collect",
        input_names=("x", "stats", "params_f"),
        output_names=("counts", "c_ids", "c_vals"),
        source=read_gpu_source("sample_topkp_collect.metal"),
        atomic_outputs=True,
    )
    stats = _topkp_stats(l2, params_f)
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
    # Only read occupied slots. The collector stores float bits in atomic uints.
    stats_h = memoryview(stats)
    counts_h = memoryview(counts)
    ids_h = memoryview(c_ids)
    vals_h = memoryview(c_vals).cast("B").cast("f")

    # Batch overflowing rows into one stable device sort. For bounded k
    # only the highest k values and original IDs need to reach Python.
    dense: dict[int, list[tuple[int, float]]] = {}
    if top_k is not None and top_k <= _TOPKP_CAP:
        overflow = [i for i in range(rows) if counts_h[i] > _TOPKP_CAP]
        if overflow:
            subset = l2 if len(overflow) == rows else l2[mx.array(overflow)]
            ids = mx.argsort(mx.where(mx.isfinite(subset), -subset, mx.inf), axis=-1)[:, :top_k]
            values = mx.take_along_axis(subset, ids, axis=-1)
            mx.eval(ids, values)
            for i, tokens, scores in zip(overflow, ids.tolist(), values.tolist()):
                dense[i] = list(zip(tokens, scores))

    def full_row(row: int) -> list[tuple[int, float]]:
        if row in dense:
            return dense[row]
        # A single dense row must not materialize the rest of a sparse batch.
        values = memoryview(l2)[row:row + 1].tolist()[0]
        finite = ((i, v) for i, v in enumerate(values) if math.isfinite(v))
        if top_k is not None and top_k < vocab:
            return heapq.nsmallest(top_k, finite, key=order)
        return sorted(finite, key=order)

    def order(item):
        return -item[1], item[0]

    out: list[int] = []
    for r in range(rows):
        gm, tot = stats_h[r * 2], stats_h[r * 2 + 1]
        cnt = counts_h[r]
        pos = base_pos + r
        sparse = 0 < cnt <= _TOPKP_CAP
        if sparse:
            cands = [(ids_h[r, j], vals_h[r * _TOPKP_CAP + j]) for j in range(cnt)]
            cands.sort(key=order)
            if top_k is not None:
                cands = cands[:top_k]
        else:
            cands = full_row(r)

        # The sparse prefix suffices once it covers either requested cutoff.
        # Otherwise include the tail, even for a top-k-only request.
        while cands:
            if top_p < 1.0 and tot > 0.0:
                cum = 0.0
                for i, (_, z) in enumerate(cands):
                    cum += math.exp((z - gm) * inv_temp) / tot
                    if cum >= top_p:
                        cands = cands[:i + 1]
                        break
                if cum >= top_p:
                    break
            if not sparse or cnt == vocab or (top_k is not None and cnt >= top_k):
                break
            cands = full_row(r)
            sparse = False
        if not cands:
            out.append(0)
            continue
        best_sc = float("-inf")
        best_tok = cands[0][0]
        for tok, z in cands:
            sc = _f32(_f32(z) * inv_temp + gumbel_noise_f32(seed, pos, tok))
            if sc > best_sc or (sc == best_sc and tok < best_tok):
                best_sc = sc
                best_tok = tok
        out.append(int(best_tok))
    return out
