from __future__ import annotations

from functools import lru_cache
import json
from math import prod

from . import device
from ._contracts import Dispatch, Exactness, Output
from ._paths import kernels_root, read_include

_PROFILE = json.loads((kernels_root() / "projections.json").read_bytes())
_G17D = _PROFILE["g17d"]
MPP_TILE = tuple(_PROFILE["mpp_tile"])


def gemv_params(n_out: int, k: int) -> tuple[int, int, int, int, int, int]:
    """Return BM, BN, SM, SN, TM and TN for the Metal GEMV reduction tree."""
    p = _PROFILE["gemv"]
    if k <= p["short_k_max"]:
        bm, bn, sm, sn, tm, tn = p["short_k"]
    elif k >= p["split_k_ratio"] * n_out:
        bm, bn, sm, sn, tm, tn = p["split_k"]
    else:
        bm, bn, sm, sn, tm, tn = p["default"]
        if n_out >= p["wide_output_min"]:
            bm = p["wide_output_bm"]
    return bm, bn, sm, sn, tm if n_out >= tm else 1, tn


@lru_cache(maxsize=128)
def multirow_gemv(rows, k, n, dtype, *, router16=False, cuts=None):
    bm, bn, sm, sn, tm, tn = gemv_params(n, k)
    route = ()
    if cuts is not None:
        name = "multirow_gemv_qkv3"
        route = tuple(zip(("C0", "C1", "C2"), cuts, strict=True))
        if any(c % tm for c in cuts):
            tm = 1
    elif router16:
        name = "multirow_gemv_router16"
        tm = 1
    else:
        name = "multirow_gemv_bf16"
    per_group = bm * sm * tm
    threads = 32 * bn * bm
    return Dispatch(
        name, inputs=("mat", "vec"), outputs=(Output("out", (rows, n), dtype),),
        templates=(("T", dtype), ("R", rows), ("IN", k), ("OUT", n), *route,
                   ("BM", bm), ("BN", bn), ("SM", sm), ("SN", sn), ("TM", tm), ("TN", tn)),
        grid=((n + per_group - 1) // per_group * threads, 1, 1), threadgroup=(threads, 1, 1),
        header=read_include("multirow_gemv.h"), exactness=Exactness.BIT_EXACT_MLX,
    )


@lru_cache(maxsize=128)
def wide_gemv(rows, k, n, dtype, sgs, rps):
    groups = (n + sgs * rps - 1) // (sgs * rps)
    return Dispatch(
        "wide_gemv", inputs=("mat", "xv"), outputs=(Output("out", (rows, n), dtype),),
        templates=(("T", dtype), ("V", rows), ("K", k), ("N", n), ("SGS", sgs), ("RPS", rps)),
        grid=(groups * 32 * sgs, 1, 1), threadgroup=(32 * sgs, 1, 1), exactness=Exactness.REORDERED_FP32,
    )


@lru_cache(maxsize=128)
def gdn_input_gemv(k, hk, hv, bf16):
    tm = _PROFILE["gdn_tm"]
    channels = (2 * hk + hv) * 128
    groups = (channels + hv * 128) // (8 * tm) + 2 * ((hv + 3) // 4)
    return Dispatch(
        "gdn_input_gemv", inputs=("x", "w_qkv", "w_z", "w_a", "w_b"),
        outputs=(Output("qkv", (1, 1, channels), bf16), Output("z", (1, 1, hv, 128), bf16),
                 Output("a_out", (1, 1, hv), bf16), Output("b_out", (1, 1, hv), bf16)),
        templates=(("IN", k), ("HK", hk), ("HV", hv), ("TM", tm)),
        grid=(256 * groups, 1, 1), threadgroup=(256, 1, 1),
        header=read_include("multirow_gemv.h"), exactness=Exactness.BIT_EXACT_MLX,
    )


def swiglu_tm(n, k):
    if device.is_g17d():
        if [n, k] == _G17D["split_pair"]:
            return 1
        if [n, k] in _G17D["mlx_tm4"]:
            return 4
    return _PROFILE["swiglu_tm"]


def swiglu_stripe(rows, n, k):
    if device.is_g17d():
        for entry in _G17D["encoder_stripes"]:
            if n == entry["n"] and k == entry["k"] and rows in entry["rows"]:
                return rows // MPP_TILE[0]
    return 1


@lru_cache(maxsize=128)
def swiglu_gemv(shape, n, bf16, tm):
    return Dispatch(
        "swiglu_gemv", inputs=("gate", "up", "x"), outputs=(Output("y", (*shape[:-1], n), bf16),),
        templates=(("IN", shape[-1]), ("OUT", n), ("TM", tm)),
        grid=(32, (n + tm - 1) // tm, prod(shape[:-1])), threadgroup=(32, 4, 1),
        header=read_include("bf16_math.h"), exactness=Exactness.BIT_EXACT_MLX,
    )


@lru_cache(maxsize=128)
def mpp_swiglu_gemm(shape, n, bf16, stripe):
    bm, bn, bk, sg = MPP_TILE
    m, k = prod(shape[:-1]), shape[-1]
    return Dispatch(
        "mpp_swiglu_gemm", inputs=("gate", "up", "x"), outputs=(Output("y", (*shape[:-1], n), bf16),),
        templates=(("M", m), ("K", k), ("N", n), ("BM", bm), ("BN", bn), ("BK", bk),
                   ("SG", sg), ("STRIPE", stripe)),
        grid=(sg * 32 * (n // bn) * stripe, m // (bm * stripe), 1), threadgroup=(sg * 32, 1, 1),
        header=read_include("metal_tensor_mpp.h") + "\n" + read_include("bf16_math.h"),
        exactness=Exactness.REORDERED_FP32,
    )


def lossless_geometry(n, k, paired):
    policy = _PROFILE["lossless"]
    split = paired and [n, k] == _G17D["split_pair"] and device.is_g17d()
    if paired:
        tm = policy["paired_tm"] if k >= policy["paired_min_k"] and not split else 1
    else:
        tm = policy["wide_tm"] if n >= policy["wide_min_n"] else 1
    return tm, split


@lru_cache(maxsize=128)
def lossless_pack(n, k, paired, word, byte=None):
    groups = n * (k // 128) * (2 if paired else 1)
    name = "lossless_bf16_pack_pair" if paired else "lossless_bf16_pack"
    return Dispatch(
        name + ("_shared" if byte is not None else ""), source_name=name,
        inputs=("weight", "up") if paired else ("weight",),
        outputs=(Output("payload", (groups * 32,), word), Output("exponent", (groups * 16,), word),
                 Output("descriptors", (groups,), word if byte is None else byte)),
        templates=(("G", k // 128),) if paired else (),
        grid=(32 * groups, 1, 1), threadgroup=(256, 1, 1), header=read_include("lossless_bf16.h"),
    )


@lru_cache(maxsize=128)
def lossless_compact(k, groups, paired, count, word, bf16):
    return Dispatch(
        "lossless_bf16_compact", inputs=("weight", "up", "bases", "ranks"),
        outputs=(Output("descriptors", (groups,), word), Output("overflow", (count, 128), bf16)),
        templates=(("G", k // 128), ("SWIGLU", int(paired))),
        grid=(groups, 1, 1), threadgroup=(256, 1, 1), header=read_include("lossless_bf16.h"),
    )


@lru_cache(maxsize=128)
def lossless_gemv(shape, n, bf16, paired, tm, split, *, shared=False, fused_silu=False):
    name = "lossless_bf16_gemv"
    header = read_include("bf16_math.h")
    if shared:
        header += "\n#define MI_BF16_SOURCE_FALLBACK 1\n"
    raw = ("weight", "up") if shared else ("overflow",)
    group = (64, 1, 1) if split else (32, 4, 1)
    return Dispatch(
        name + ("_shared" if shared else ""), source_name=name,
        inputs=("payload", "exponent", "descriptors", *raw, "x"),
        outputs=(Output("y", (*shape[:-1], n), bf16),),
        templates=(("IN", shape[-1]), ("OUT", n), ("TM", tm), ("SWIGLU", int(paired)),
                   ("FUSED_SILU", int(fused_silu)), ("SPLIT_PAIR", int(split))),
        grid=(group[0], (n + tm - 1) // tm, prod(shape[:-1])), threadgroup=group, header=header,
        exactness=Exactness.REORDERED_FP32 if fused_silu else Exactness.BIT_EXACT_MLX,
    )


@lru_cache(maxsize=128)
def expert_projection(rows, top_k, k, n, slots, bf16, *, swiglu, fp8, vectorized):
    name = ("block_fp8" if fp8 else "bf16_moe") + ("_swiglu" if swiglu else "_down")
    if swiglu:
        inputs = ("x", "ids", "gate", "gate_scales", "up", "up_scales") if fp8 else ("x", "ids", "gate", "up")
        tile, output = 2, Output("act", (rows * top_k, n), bf16)
    else:
        inputs = ("act", "ids", "down", "down_scales") if fp8 else ("act", "ids", "down")
        tile, output = 4, Output("y", (rows, top_k, 1, n), bf16)
    templates = (("IN", k), ("OUT", n), ("TOPK", top_k), ("TM", tile), ("DIRECT", slots is None))
    if fp8:
        templates += (("VECTORIZED", vectorized),)
    return Dispatch(
        name, inputs=inputs, outputs=(output,), templates=templates,
        grid=(32, n // tile, rows * top_k if slots is None else slots), threadgroup=(32, 4, 1),
        header="\n".join(read_include(h) for h in ("moe_slot_m4_lut.h", "bf16_math.h", "expert_gemv.h")),
        exactness=Exactness.QUANTIZED if fp8 else Exactness.REORDERED_FP32,
    )
