from __future__ import annotations

from enum import Enum
from functools import lru_cache
from math import prod
from typing import NamedTuple

from ._paths import read_gpu_source, read_include


class Exactness(str, Enum):
    UNSPECIFIED = "Unspecified"
    BIT_EXACT_MLX = "BitExactMlx"
    REORDERED_FP32 = "ReorderedFp32"
    QUANTIZED = "Quantized"


class Output(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: object


class Dispatch(NamedTuple):
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[Output, ...]
    templates: tuple[tuple[str, object], ...]
    grid: tuple[int, int, int]
    threadgroup: tuple[int, int, int]
    header: str = ""
    source_name: str = ""
    exactness: Exactness = Exactness.UNSPECIFIED
    row_contiguous: bool = True

    @property
    def body(self):
        return (self.source_name or self.name) + ".metal"

    @property
    def input_bindings(self):
        return _input_bindings(self.body, self.inputs)


@lru_cache(maxsize=128)
def _input_bindings(body, inputs):
    source = read_gpu_source(body)
    bindings = []
    for name in inputs:
        bindings.append((name, ""))
        for suffix in ("_shape", "_strides", "_ndim"):
            if name + suffix in source:
                bindings.append((name, suffix))
    return tuple(bindings)


@lru_cache(maxsize=128)
def h3_quantize(rows, width, int8, float32) -> Dispatch:
    return Dispatch(
        "h3_quantize_bf16_int8_rows",
        inputs=("input",),
        outputs=(Output("output", (rows, width), int8), Output("scales", (rows,), float32)),
        templates=(("ROWS", rows), ("WIDTH", width)),
        grid=(rows * 256, 1, 1), threadgroup=(256, 1, 1), header=read_include("h3_quantize.h"),
        exactness=Exactness.QUANTIZED,
    )


@lru_cache(maxsize=128)
def paged_decode(batch, hq, hkv, dim, block_size, max_blocks, splits, dtype, float32) -> tuple[Dispatch, ...]:
    tile = 1
    if splits > 1:
        max_sums_per_simdgroup = 512
        tile = next(t for t in (4, 2, 1) if hq % (t * hkv) == 0 and dim * t <= max_sums_per_simdgroup)
    output = Output("out", (batch, hq, dim), dtype)
    dest = output if splits == 1 else Output("out", (batch, hq, splits * (dim + 2)), float32)
    first = Dispatch(
        "paged_attention_decode",
        inputs=("query", "k_cache", "v_cache", "block_tables", "context_lens", "scale"),
        outputs=(dest,),
        templates=(("T", dtype), ("PARTS", splits), ("Q_TILE", tile), ("HQ", hq), ("HKV", hkv),
                   ("HEAD_DIM", dim), ("BLOCK_SIZE", block_size), ("MAX_BLOCKS_PER_SEQ", max_blocks)),
        grid=(256 * (hq // tile), batch, splits), threadgroup=(256, 1, 1),
        exactness=Exactness.REORDERED_FP32,
    )
    if splits == 1:
        return (first,)
    reduce = Dispatch(
        "paged_attention_reduce", inputs=("partials",), outputs=(output,),
        templates=(("T", dtype), ("HQ", hq), ("HEAD_DIM", dim), ("PARTS", splits)),
        grid=(32 * hq, batch, 1), threadgroup=(32, 1, 1), exactness=Exactness.REORDERED_FP32,
    )
    return first, reduce


@lru_cache(maxsize=128)
def h3_qkv(name, seq, heads, rope_half, grouped, bf16) -> Dispatch:
    return Dispatch(
        name, inputs=("qkv", "q_weight", "k_weight", "rope_cos", "rope_sin", "eps"),
        outputs=tuple(Output(key, (seq, heads, 128), bf16) for key in ("query", "key", "value")),
        templates=(("SEQ", seq), ("HEADS", heads), ("ROPE_HALF", rope_half), ("GROUPED", grouped)),
        grid=(((heads + 3) // 4) * 128, seq, 1), threadgroup=(128, 1, 1),
        exactness=Exactness.BIT_EXACT_MLX if name == "h3_qkv_rope_bf16_simd" else Exactness.REORDERED_FP32,
    )


@lru_cache(maxsize=128)
def h3_adaln(config, quantize, bf16, int8, float32) -> Dispatch:
    params = dict(config)
    shape = params["ROWS"], params["WIDTH"]
    header = read_include("h3_adaln.h")
    if quantize:
        name = "h3_gate_adaln_quantize_int8"
        header += "\n" + read_include("h3_quantize.h")
        result = Output("quantized", shape, int8), Output("quantized_scales", (shape[0],), float32)
    else:
        name = "h3_gate_adaln_bf16_exact_simd"
        result = (Output("output", shape, bf16),)
    return Dispatch(
        name, inputs=("residual", "branch", "gate_modulation", "row_map", "weight", "norm_modulation", "eps"),
        outputs=(Output("gated_residual", shape, bf16), *result), templates=config,
        grid=(shape[0] * 256, 1, 1), threadgroup=(256, 1, 1), header=header,
        exactness=Exactness.QUANTIZED if quantize else Exactness.REORDERED_FP32,
    )


@lru_cache(maxsize=128)
def gdn_fused_prep(shape, taps, hk, hv, dk, dv, eps, q_scale, k_scale, dtype) -> Dispatch:
    length, channels = shape[-2:]
    qs = dk ** -0.5 if q_scale is None else q_scale
    header = (
        f"constant constexpr float EPSILON = {eps:.9e}f;\n"
        f"constant constexpr float QSCALE = {qs:.9e}f;\n"
        f"constant constexpr float KSCALE = {k_scale:.9e}f;\n"
    )
    suffix = f"{eps:.9e}_{qs:.9e}_{k_scale:.9e}".replace(".", "_").replace("-", "m").replace("+", "p")
    qk = (*shape[:-1], hk, dk)
    return Dispatch(
        f"gdn_fused_prep_{suffix}", source_name="gdn_fused_prep",
        inputs=("x", "weight", "length"),
        outputs=(Output("q", qk, dtype), Output("k", qk, dtype), Output("v", (*shape[:-1], hv, dv), dtype)),
        templates=(("InT", dtype), ("C", channels), ("S", taps), ("Hk", hk), ("Hv", hv), ("Dk", dk), ("Dv", dv)),
        grid=(32, ((length + 3) // 4) * 4, hv), threadgroup=(32, 4, 1), header=header,
    )


@lru_cache(maxsize=128)
def causal_depthwise_conv(length, channels, dtype) -> Dispatch:
    time_tg = 1
    while time_tg * 2 <= min(32, length):
        time_tg *= 2
    return Dispatch(
        "causal_depthwise_conv", inputs=("x", "weight", "length", "kernel_size"),
        outputs=(Output("out", (1, length, channels), dtype),), templates=(("InT", dtype), ("C", channels)),
        grid=(channels, length, 1), threadgroup=(min(1024 // time_tg, channels), time_tg, 1),
    )


@lru_cache(maxsize=128)
def attn_res(shape, blocks, queries, regs, float32) -> Dispatch:
    rows, hidden = prod(shape[:-1]), shape[-1]
    tg = 256
    cached = regs and rows <= 8 and hidden == 2304 and queries <= 4
    header = f"#define MI_ATTN_BLOCKS {blocks}\n"
    if cached:
        header += "#define MI_ATTN_CACHE 1\n"
    return Dispatch(
        f"attn_res_{blocks}_{int(cached)}", source_name="attn_res",
        inputs=(*(f"b{i}" for i in range(blocks)), "p", "query", "scale"),
        outputs=(Output("out", (*shape[:-1], queries, hidden), float32),),
        templates=(("Q", queries), ("H", hidden), ("TG", tg)),
        grid=(rows * tg, 1, 1), threadgroup=(tg, 1, 1), header=header,
        exactness=Exactness.REORDERED_FP32,
    )


@lru_cache(maxsize=128)
def moe_swiglu_scaled(shape, dtype, has_s, *, vectorize) -> Dispatch:
    pairs, width = prod(shape[:-1]), shape[-1] // 2
    lanes = 4 if vectorize and pairs >= 64 and width % 4 == 0 else 1
    threads = width // lanes
    group = 144 if lanes == 4 and threads % 144 == 0 else min(threads, 256)
    return Dispatch(
        f"moe_swiglu_scaled_{lanes}", source_name="moe_swiglu_scaled",
        inputs=("y", "idx", "gs", "c", "gcap", "ucap"),
        outputs=(Output("act", (*shape[:-1], width), dtype),),
        templates=(("T", dtype), ("I", width), ("HAS_S", has_s)),
        grid=(threads, pairs, 1), threadgroup=(group, 1, 1),
        header=f"\n#pragma clang fp contract(off)\n#define MI_SWIGLU_PAIRS {lanes}\n",
    )


@lru_cache(maxsize=128)
def sample_gumbel(rows, vocab, float32, uint32, *, preamble="") -> tuple[Dispatch, Dispatch]:
    chunk, tg = 2048, 256
    nc = (vocab + chunk - 1) // chunk
    header = preamble + read_include("gumbel_splitmix64.h")
    first = Dispatch(
        "sample_gumbel_p1", inputs=("x", "meta_u", "inv_t"),
        outputs=(Output("pv", (rows, nc), float32), Output("pi", (rows, nc), uint32)),
        templates=(("N", vocab), ("NC", nc), ("CH", chunk), ("TG", tg)),
        grid=(nc * tg, rows, 1), threadgroup=(tg, 1, 1), header=header,
    )
    reduce = Dispatch(
        "argmax_p2", inputs=("pv", "pi"), outputs=(Output("out", (rows,), uint32),),
        templates=(("NC", nc), ("TG", tg)),
        grid=(tg, rows, 1), threadgroup=(tg, 1, 1), header=header,
    )
    return first, reduce


@lru_cache(maxsize=128)
def gated_delta_prefill(batch, length, hk, hv, lanes, bf16, float32) -> Dispatch:
    return Dispatch(
        "gated_delta_prefill", inputs=("q", "k", "v", "g", "beta", "state"),
        outputs=(Output("y", (batch, length, hv, 128), bf16),
                 Output("next_state", (batch, hv, 128, 128), float32)),
        templates=(("HK", hk), ("HV", hv), ("LANES", lanes)),
        grid=(32, 4 * lanes, batch * hv), threadgroup=(32, 2, 1),
        header=read_include("gdn_mlx.h"), exactness=Exactness.REORDERED_FP32,
    )


@lru_cache(maxsize=128)
def qsa_indexer(rows, keys, mpp, float32) -> Dispatch:
    name = "qsa_indexer_scores"
    templates = ()
    grid, group = (32 * ((keys + 7) // 8), (rows + 1) // 2, 1), (32, 1, 1)
    if mpp:
        name += "_mpp"
        bm, bn, bk, sg = 32, 64, 64, 4
        templates = (("BM", bm), ("BN", bn), ("BK", bk), ("SG", sg))
        grid, group = (sg * 32 * (keys // bn), rows // bm, 1), (sg * 32, 1, 1)
    return Dispatch(
        name, inputs=("q", "k", "params"), outputs=(Output("out", (1, rows, keys), float32),),
        templates=templates, grid=grid, threadgroup=group,
        header=read_include("metal_tensor_mpp.h") if mpp else "", exactness=Exactness.REORDERED_FP32,
    )


@lru_cache(maxsize=128)
def qsa_mask(rows, blocks, top_k, tail, groups, boolean) -> Dispatch:
    threads = 32 * groups
    items = (blocks + threads - 1) // threads
    return Dispatch(
        "qsa_block_mask", source_name="qsa_decode_select_mask", inputs=("scores",),
        outputs=(Output("mask", (rows, 4 * blocks + tail), boolean),),
        templates=(("GROUPS", groups), ("ITEMS", items), ("K", top_k), ("TAIL", tail)),
        grid=(threads, rows, 1), threadgroup=(threads, 1, 1), header=read_include("topk_radix.h"),
    )


@lru_cache(maxsize=128)
def qsa_prep(rows, hq, hk, bf16) -> Dispatch:
    return Dispatch(
        "qsa_prep_qk", inputs=("q_proj", "k_proj", "q_scale", "k_scale", "positions", "inv_freq", "eps"),
        outputs=(Output("queries", (1, hq, rows, 256), bf16), Output("keys", (1, hk, rows, 256), bf16)),
        templates=(("QH", hq), ("KH", hk)), grid=(32, hq + hk, rows), threadgroup=(32, 4, 1),
        header=read_include("qsa_rope.h"),
    )


@lru_cache(maxsize=128)
def qsa_decode_scores(blocks, float32) -> Dispatch:
    return Dispatch(
        "qsa_decode_scores", source_name="qsa_decode_index_score",
        inputs=("q_raw", "pooled_keys", "q_scale", "positions", "inv_freq", "eps"),
        outputs=(Output("scores", (1, blocks), float32),), templates=(),
        grid=(128 * ((blocks + 3) // 4), 1, 1), threadgroup=(128, 1, 1),
        header=read_include("qsa_rope.h"), exactness=Exactness.REORDERED_FP32,
    )


@lru_cache(maxsize=128)
def qsa_attention(hq, hk, splits, masked, bf16, float32) -> tuple[Dispatch, Dispatch]:
    hpt = 1
    if not masked and hq // hk == 8:
        hpt = {128: 2, 512: 4, 1024: 4}.get(splits, 1)
    groups = hq // hk // hpt
    first = Dispatch(
        "qsa_masked_sdpa_pass1" if masked else "qsa_dense_sdpa_pass1",
        inputs=("queries", "keys", "values", "scale") + (("mask",) if masked else ()),
        outputs=(Output("partials", (hq, splits, 256), bf16), Output("sums", (hq, splits), float32),
                 Output("maxs", (hq, splits), float32)),
        templates=(("BLOCKS", splits), ("HPT", hpt)), grid=(32 * hk, groups, splits), threadgroup=(32, groups, 1),
        header=read_include("qsa_sdpa.h"), row_contiguous=False, exactness=Exactness.REORDERED_FP32,
    )
    reduce = Dispatch(
        "qsa_sdpa_pass2_gate", inputs=("partials", "sums", "maxs", "q_proj"),
        outputs=(Output("out", (1, 1, hq * 256), bf16),), templates=(("BLOCKS", splits),),
        grid=(1024 * hq, 1, 1), threadgroup=(1024, 1, 1),
        header=read_include("bf16_math.h"), exactness=Exactness.REORDERED_FP32,
    )
    return first, reduce
