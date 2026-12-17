"""Drop-in PyTorch MPS Metal kernel wrappers backed by MetalInfer's MSL library.

Supports both functional (allocating output tensors) and true zero-copy in-place
(`inout`) operations such as `paged_kv_write`.\n"""
from __future__ import annotations

from typing import Optional

import torch

from .._validation import check_h3_qkv, check_gdn_prep, check_paged_decode, check_sampling, h3_adaln_config, paged_heads_per_tile
from ._mps_loader import compile_mps_kernel, dtype_to_msl, ensure_mps_contiguous, scalar_f32, scalar_i32, read_include


def paged_kv_write(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """True in-place PagedAttention KV-cache scatter (zero-copy mutation).

    Uses ``kernels/gpu/paged_kv_write.metal``.
    Mutates ``k_cache`` and ``v_cache`` (shape ``[NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM]``)
    directly in place at slots given by ``slot_mapping`` (``[NUM_TOKENS]`` int32; ``< 0`` skipped).
    Returns ``(k_cache, v_cache)`` with unchanged storage pointers.
    """
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError(f"expected key/value [NUM_TOKENS, HKV, HEAD_DIM], got {key.shape} / {value.shape}")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError(f"expected k_cache/v_cache [NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM], got {k_cache.shape}")
    if not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("k_cache and v_cache must be contiguous for true in-place writes")
    if k_cache.device.type != "mps" or v_cache.device.type != "mps":
        raise ValueError("k_cache and v_cache must be on device 'mps'")

    num_tokens, hkv, head_dim = key.shape
    _, block_size, hkv_c, d_c = k_cache.shape
    if slot_mapping.shape != (num_tokens,):
        raise ValueError(f"expected slot_mapping [{num_tokens}], got {slot_mapping.shape}")
    if (hkv_c != hkv or d_c != head_dim
            or not (key.dtype == value.dtype == k_cache.dtype == v_cache.dtype)):
        raise ValueError("key/value shape or dtype mismatch with k_cache/v_cache")

    k_in = ensure_mps_contiguous(key, "key")
    v_in = ensure_mps_contiguous(value, "value")
    slots = ensure_mps_contiguous(slot_mapping.to(torch.int32), "slot_mapping")
    msl_t = dtype_to_msl(k_in.dtype)

    fn = compile_mps_kernel(
        "metalinfer_paged_kv_write",
        "paged_kv_write.metal",
        input_specs=(("key", msl_t), ("value", msl_t), ("slot_mapping", "int")),
        mutable_specs=(("k_cache", msl_t), ("v_cache", msl_t)),
        templates=(
            ("T", "dtype", msl_t),
            ("NUM_TOKENS", "int", num_tokens),
            ("HKV", "int", hkv),
            ("HEAD_DIM", "int", head_dim),
            ("BLOCK_SIZE", "int", block_size),
        ),
    )
    fn(
        k_in,
        v_in,
        slots,
        k_cache,
        v_cache,
        threads=(head_dim, hkv, num_tokens),
        group_size=(min(head_dim, 256), 1, 1),
    )
    return k_cache, v_cache


def paged_attention_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: Optional[float] = None,
    splits: int = 1,
) -> torch.Tensor:
    """8-SIMD-group online-softmax GQA PagedAttention decode on PyTorch MPS.

    ``splits=1`` uses one dispatch. Larger values (up to 256) stripe the
    context and reduce FP32 partials, using 4 * B * HQ * splits * (D + 2)
    bytes of scratch. The reduction order can change rounding.
    Empty contexts give zero. Head dimensions must be multiples of 32 up to 512.
    Page IDs outside the physical pool are ignored.
    """
    sc = check_paged_decode(query, k_cache, v_cache, block_tables, context_lens, scale, splits)
    batch, hq, head_dim = query.shape
    _, block_size, hkv, _ = k_cache.shape
    max_blocks = block_tables.shape[1]
    tile = paged_heads_per_tile(hq, hkv, head_dim, splits)

    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("expected BF16, F16 or F32 query dtype")
    q_in = ensure_mps_contiguous(query, "query")
    kc = ensure_mps_contiguous(k_cache, "k_cache")
    vc = ensure_mps_contiguous(v_cache, "v_cache")
    bt = ensure_mps_contiguous(block_tables.to(torch.int32), "block_tables")
    cl = ensure_mps_contiguous(context_lens.to(torch.int32), "context_lens")
    sc_t = scalar_f32(sc)
    out = torch.empty((batch, hq, head_dim), dtype=q_in.dtype, device="mps")
    msl_t = dtype_to_msl(q_in.dtype)

    dest = out if splits == 1 else torch.empty(
        (batch, hq, splits * (head_dim + 2)), device="mps", dtype=torch.float32,
    )
    fn = compile_mps_kernel(
        "metalinfer_paged_attention_decode",
        "paged_attention_decode.metal",
        input_specs=(
            ("query", msl_t),
            ("k_cache", msl_t),
            ("k_cache_shape", "int"),
            ("v_cache", msl_t),
            ("block_tables", "int"),
            ("context_lens", "int"),
            ("scale", "float"),
        ),
        mutable_specs=(("out", dtype_to_msl(dest.dtype)),),
        templates=(
            ("T", "dtype", msl_t),
            ("PARTS", "int", splits),
            ("Q_TILE", "int", tile),
            ("HQ", "int", hq),
            ("HKV", "int", hkv),
            ("HEAD_DIM", "int", head_dim),
            ("BLOCK_SIZE", "int", block_size),
            ("MAX_BLOCKS_PER_SEQ", "int", max_blocks),
        ),
    )
    fn(
        q_in, kc, scalar_i32(kc.shape[0]), vc, bt, cl, sc_t, dest,
        threads=(256 * (hq // tile), batch, splits),
        group_size=(256, 1, 1),
    )
    if splits > 1:
        reduce = compile_mps_kernel(
            "metalinfer_paged_attention_reduce", "paged_attention_reduce.metal",
            input_specs=(("partials", "float"),), mutable_specs=(("out", msl_t),),
            templates=(("T", "dtype", msl_t), ("HQ", "int", hq),
                       ("HEAD_DIM", "int", head_dim), ("PARTS", "int", splits)),
        )
        reduce(dest, out, threads=(32 * hq, batch, 1), group_size=(32, 1, 1))
    return out


def h3_quantize_bf16_int8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row symmetric BF16 -> INT8 quantizer on PyTorch MPS.

    Uses ``kernels/gpu/h3_quantize_bf16_int8_rows.metal``.
    """
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError(f"expected 2D [ROWS, WIDTH], got {x.shape}")
    rows, width = x.shape
    x_in = ensure_mps_contiguous(x.to(torch.bfloat16), "x")
    out_q = torch.empty((rows, width), dtype=torch.int8, device="mps")
    out_s = torch.empty((rows,), dtype=torch.float32, device="mps")

    fn = compile_mps_kernel(
        "metalinfer_h3_quantize_bf16_int8_rows",
        "h3_quantize_bf16_int8_rows.metal",
        header=read_include("h3_quantize.h"),
        input_specs=(("input", "bfloat"),),
        mutable_specs=(("output", "int8_t"), ("scales", "float")),
        templates=(("ROWS", "int", rows), ("WIDTH", "int", width)),
    )
    fn(x_in, out_q, out_s, threads=(rows * 256, 1, 1), group_size=(256, 1, 1))
    return out_q, out_s


def h3_qkv_rope_bf16(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    *,
    num_heads: int,
    grouped: bool = False,
    eps: float = 1e-6,
    norm_mode: str = "h3",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cooperative BF16 QKV split + Q/K RMSNorm + split-half RoPE (D=128) on PyTorch MPS.

    The default ``norm_mode="h3"`` retains serial FP32 accumulation.
    ``"mlx"`` uses a parallel reduction and BF16 rounding before and after
    the norm weight. It requires a rotary half width divisible by four.
    """
    name = check_h3_qkv(qkv, q_weight, k_weight, rope_cos, rope_sin, num_heads, grouped, eps, norm_mode)
    seq = qkv.shape[0]
    rope_half = rope_cos.shape[1]
    qkv_in = ensure_mps_contiguous(qkv.to(torch.bfloat16), "qkv")
    qw = ensure_mps_contiguous(q_weight.to(torch.bfloat16), "q_weight")
    kw = ensure_mps_contiguous(k_weight.to(torch.bfloat16), "k_weight")
    rc = ensure_mps_contiguous(rope_cos.to(torch.bfloat16), "rope_cos")
    rs = ensure_mps_contiguous(rope_sin.to(torch.bfloat16), "rope_sin")
    eps_t = scalar_f32(eps)
    q_out = torch.empty((seq, num_heads, 128), dtype=torch.bfloat16, device="mps")
    k_out = torch.empty((seq, num_heads, 128), dtype=torch.bfloat16, device="mps")
    v_out = torch.empty((seq, num_heads, 128), dtype=torch.bfloat16, device="mps")

    head_groups = (num_heads + 3) // 4
    fn = compile_mps_kernel(
        f"metalinfer_{name}",
        f"{name}.metal",
        input_specs=(
            ("qkv", "bfloat"),
            ("q_weight", "bfloat"),
            ("k_weight", "bfloat"),
            ("rope_cos", "bfloat"),
            ("rope_sin", "bfloat"),
            ("eps", "float"),
        ),
        mutable_specs=(("query", "bfloat"), ("key", "bfloat"), ("value", "bfloat")),
        templates=(
            ("SEQ", "int", seq),
            ("HEADS", "int", num_heads),
            ("ROPE_HALF", "int", rope_half),
            ("GROUPED", "bool", grouped),
        ),
    )
    fn(
        qkv_in, qw, kw, rc, rs, eps_t, q_out, k_out, v_out,
        threads=(head_groups * 128, seq, 1),
        group_size=(128, 1, 1),
    )
    return q_out, k_out, v_out


def _h3_adaln(residual, branch, gate, row_map, weight, modulation,
              gate_slot, shift_slot, scale_slot, eps, *, quantize):
    config = h3_adaln_config(residual, branch, gate, row_map, weight, modulation,
                             gate_slot, shift_slot, scale_slot, eps)
    rows, width = residual.shape
    body = "h3_gate_adaln_quantize_int8" if quantize else "h3_gate_adaln_bf16_exact_simd"
    header = read_include("h3_adaln.h")
    if quantize:
        header += "\n" + read_include("h3_quantize.h")
    inputs = (
        ("residual", "bfloat"), ("branch", "bfloat"), ("gate_modulation", "bfloat"),
        ("row_map", "uint"), ("weight", "bfloat"), ("norm_modulation", "bfloat"), ("eps", "float"),
    )
    mutable = (("gated_residual", "bfloat"), ("quantized", "int8_t"), ("quantized_scales", "float")) if quantize else (
        ("gated_residual", "bfloat"), ("output", "bfloat"),
    )
    fn = compile_mps_kernel(
        f"metalinfer_{body}", f"{body}.metal", header=header, input_specs=inputs, mutable_specs=mutable,
        templates=tuple((k, "int", v) for k, v in config),
    )
    args = [ensure_mps_contiguous(x.to(torch.int32 if t == "uint" else torch.bfloat16), name)
            for x, (name, t) in zip((residual, branch, gate, row_map, weight, modulation), inputs[:-1])]
    outputs = (
        torch.empty((rows, width), dtype=torch.bfloat16, device="mps"),
        torch.empty((rows, width), dtype=torch.int8 if quantize else torch.bfloat16, device="mps"),
    )
    if quantize:
        outputs += (torch.empty((rows,), dtype=torch.float32, device="mps"),)
    fn(*args, scalar_f32(eps), *outputs, threads=(rows * 256, 1, 1), group_size=(256, 1, 1))
    return outputs


def h3_gate_adaln_bf16(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate_modulation: torch.Tensor,
    row_map: torch.Tensor,
    weight: torch.Tensor,
    norm_modulation: torch.Tensor,
    *,
    gate_slot: int = 2,
    shift_slot: int = 3,
    scale_slot: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 residual gate + SIMD RMSNorm + AdaLN modulation on PyTorch MPS.

    Uses ``kernels/gpu/h3_gate_adaln_bf16_exact_simd.metal``.
    The row map must contain valid zero-based condition indices.
    """
    return _h3_adaln(residual, branch, gate_modulation, row_map, weight, norm_modulation,
                     gate_slot, shift_slot, scale_slot, eps, quantize=False)


def h3_gate_adaln_quantize_int8(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate_modulation: torch.Tensor,
    row_map: torch.Tensor,
    weight: torch.Tensor,
    norm_modulation: torch.Tensor,
    *,
    gate_slot: int = 2,
    shift_slot: int = 3,
    scale_slot: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused BF16 residual gate + SIMD RMSNorm + AdaLN + dynamic INT8 quantizer on PyTorch MPS.

    Uses ``kernels/gpu/h3_gate_adaln_quantize_int8.metal``.
    The row map must contain valid zero-based condition indices.
    """
    return _h3_adaln(residual, branch, gate_modulation, row_map, weight, norm_modulation,
                     gate_slot, shift_slot, scale_slot, eps, quantize=True)


def gdn_fused_prep(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    q_scale: Optional[float] = None,
    k_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Gated-DeltaNet operand prep (conv + SiLU + Q/K/V split + L2 norm) on PyTorch MPS.

    Uses ``kernels/gpu/gdn_fused_prep.metal``.
    """
    check_gdn_prep(x, weight, num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps, q_scale, k_scale)
    squeeze = x.ndim == 2
    x2 = x if squeeze else x.reshape(x.shape[1], x.shape[2])
    length, channels = x2.shape
    s_taps = weight.shape[1]
    qs = (head_k_dim ** -0.5) if q_scale is None else q_scale
    x_in = ensure_mps_contiguous(x2, "x")
    w_in = ensure_mps_contiguous(weight, "weight")
    l_t = scalar_i32(length)
    msl_t = dtype_to_msl(x_in.dtype)
    w_msl_t = dtype_to_msl(w_in.dtype)

    q_out = torch.empty((length, num_k_heads, head_k_dim), dtype=x_in.dtype, device="mps")
    k_out = torch.empty((length, num_k_heads, head_k_dim), dtype=x_in.dtype, device="mps")
    v_out = torch.empty((length, num_v_heads, head_v_dim), dtype=x_in.dtype, device="mps")

    header = (
        f"constant constexpr float EPSILON = {eps:.9e}f;\n"
        f"constant constexpr float QSCALE = {qs:.9e}f;\n"
        f"constant constexpr float KSCALE = {k_scale:.9e}f;\n"
        "#define length (length_buf[0])\n"
    )
    fn = compile_mps_kernel(
        "metalinfer_gdn_fused_prep",
        "gdn_fused_prep.metal",
        input_specs=(("x", msl_t), ("weight", w_msl_t), ("length_buf", "int")),
        mutable_specs=(("q", msl_t), ("k", msl_t), ("v", msl_t)),
        templates=(
            ("InT", "dtype", msl_t),
            ("C", "int", channels),
            ("S", "int", s_taps),
            ("Hk", "int", num_k_heads),
            ("Hv", "int", num_v_heads),
            ("Dk", "int", head_k_dim),
            ("Dv", "int", head_v_dim),
        ),
        header=header,
    )
    tt = 4
    grid_y = ((length + tt - 1) // tt) * tt
    fn(x_in, w_in, l_t, q_out, k_out, v_out, threads=(32, grid_y, num_v_heads), group_size=(32, tt, 1))
    if not squeeze:
        q_out = q_out.reshape(1, length, num_k_heads, head_k_dim)
        k_out = k_out.reshape(1, length, num_k_heads, head_k_dim)
        v_out = v_out.reshape(1, length, num_v_heads, head_v_dim)
    return q_out, k_out, v_out


def causal_depthwise_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D convolution over ``[1, L, C]`` on PyTorch MPS.

    Uses ``kernels/gpu/causal_depthwise_conv.metal``.
    """
    if x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(f"expected x [1, L, C], got {x.shape}")
    _, length, channels = x.shape
    if weight.ndim != 2 or weight.shape[0] != channels or not weight.shape[1]:
        raise ValueError(f"expected weight [{channels}, K] with K > 0, got {weight.shape}")
    k_size = weight.shape[1]
    x_in = ensure_mps_contiguous(x, "x")
    if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        weight = weight.to(torch.float32)
    w_in = ensure_mps_contiguous(weight, "weight")
    l_t = scalar_i32(length)
    k_t = scalar_i32(k_size)
    out = torch.empty((1, length, channels), dtype=x_in.dtype, device="mps")
    msl_t = dtype_to_msl(x_in.dtype)

    time_tg = 1
    while time_tg * 2 <= 32 and time_tg * 2 <= length:
        time_tg *= 2
    chan_tg = min(1024 // time_tg, channels)

    header = "#define length (length_buf[0])\n#define kernel_size (kernel_size_buf[0])\n"
    fn = compile_mps_kernel(
        "metalinfer_causal_depthwise_conv",
        "causal_depthwise_conv.metal",
        input_specs=(("x", msl_t), ("weight", dtype_to_msl(w_in.dtype)), ("length_buf", "int"), ("kernel_size_buf", "int")),
        mutable_specs=(("out", msl_t),),
        templates=(("InT", "dtype", msl_t), ("C", "int", channels)),
        header=header,
    )
    fn(x_in, w_in, l_t, k_t, out, threads=(channels, length, 1), group_size=(chan_tg, time_tg, 1))
    return out


def attn_res(
    b0: torch.Tensor,
    b1: torch.Tensor,
    p: torch.Tensor,
    query: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Fused two-phase softmax attention-residual mix on PyTorch MPS.

    Uses ``kernels/gpu/attn_res.metal``.
    """
    if b0.ndim != 2 or b1.shape != b0.shape or p.shape != b0.shape:
        raise ValueError(f"expected matching 2D [R, H] tensors, got {b0.shape}, {b1.shape}, {p.shape}")
    rows, h = b0.shape
    if query.ndim != 2 or query.shape[1] != h:
        raise ValueError(f"expected query [Q, {h}], got {query.shape}")
    q_cnt = query.shape[0]
    tg = 256
    b0_in = ensure_mps_contiguous(b0.to(torch.float32), "b0")
    b1_in = ensure_mps_contiguous(b1.to(torch.float32), "b1")
    p_in = ensure_mps_contiguous(p.to(torch.float32), "p")
    q_in = ensure_mps_contiguous(query.to(torch.float32), "query")
    s_t = scalar_f32(scale)
    out = torch.empty((rows, q_cnt, h), dtype=torch.float32, device="mps")

    fn = compile_mps_kernel(
        "metalinfer_attn_res",
        "attn_res.metal",
        input_specs=(("b0", "float"), ("b1", "float"), ("p", "float"), ("query", "float"), ("scale", "float")),
        mutable_specs=(("out", "float"),),
        templates=(("Q", "int", q_cnt), ("H", "int", h), ("TG", "int", tg)),
    )
    fn(b0_in, b1_in, p_in, q_in, s_t, out, threads=(rows * tg, 1, 1), group_size=(tg, 1, 1))
    return out


def moe_swiglu_scaled(
    y: torch.Tensor,
    *,
    gate_cap: float = 7.0,
    up_cap: float = 7.0,
    expert_indices: Optional[torch.Tensor] = None,
    global_scales: Optional[torch.Tensor] = None,
    post_scale: float = 1.0,
) -> torch.Tensor:
    """Fused softcapped scaled MoE SwiGLU on PyTorch MPS.

    Uses ``kernels/gpu/moe_swiglu_scaled.metal``.
    """
    pairs, two_i = y.shape
    i_dim = two_i // 2
    has_s = expert_indices is not None and global_scales is not None
    y_in = ensure_mps_contiguous(y, "y")
    idx_in = ensure_mps_contiguous(expert_indices.to(torch.int32), "expert_indices") if has_s else torch.zeros((1,), dtype=torch.int32, device="mps")
    gs_in = ensure_mps_contiguous(global_scales.to(torch.float32), "global_scales") if has_s else torch.ones((1,), dtype=torch.float32, device="mps")
    c_t = scalar_f32(post_scale)
    gc_t = scalar_f32(gate_cap)
    uc_t = scalar_f32(up_cap)
    act = torch.empty((pairs, i_dim), dtype=y_in.dtype, device="mps")
    msl_t = dtype_to_msl(y_in.dtype)

    fn = compile_mps_kernel(
        "metalinfer_moe_swiglu_scaled",
        "moe_swiglu_scaled.metal",
        input_specs=(
            ("y", msl_t),
            ("idx", "uint"),
            ("gs", "float"),
            ("c", "float"),
            ("gcap", "float"),
            ("ucap", "float"),
        ),
        mutable_specs=(("act", msl_t),),
        templates=(("T", "dtype", msl_t), ("I", "int", i_dim), ("HAS_S", "bool", has_s)),
        header="#pragma STDC FP_CONTRACT OFF\n",
    )
    fn(y_in, idx_in, gs_in, c_t, gc_t, uc_t, act, threads=(i_dim, pairs, 1), group_size=(min(i_dim, 256), 1, 1))
    return act


def sample_gumbel(
    logits: torch.Tensor,
    seed: int,
    base_pos: int = 0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Deterministic GPU SplitMix64 Gumbel-Max sampling on PyTorch MPS.

    Uses ``kernels/gpu/sample_gumbel_p1.metal`` + ``kernels/gpu/argmax_p2.metal``.
    """
    check_sampling(logits, temperature)
    squeeze = logits.ndim == 1
    l2 = logits.reshape(1, -1) if squeeze else logits
    rows, vocab = l2.shape
    if l2.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        l2 = l2.to(torch.float32)
    l_in = ensure_mps_contiguous(l2, "logits")
    chunk = 2048
    tg = 256
    nc = (vocab + chunk - 1) // chunk
    # Pack u64 seed into two int32 slots (same bit pattern as uint32)
    s_lo = seed & 0xFFFFFFFF
    s_hi = (seed >> 32) & 0xFFFFFFFF
    def _to_i32(u: int) -> int:
        return u - 0x100000000 if u >= 0x80000000 else u
    meta = torch.tensor([_to_i32(s_lo), _to_i32(s_hi), _to_i32(base_pos & 0xFFFFFFFF)], dtype=torch.int32, device="mps")
    inv_t = scalar_f32(1.0 / temperature)
    pv = torch.empty((rows, nc), dtype=torch.float32, device="mps")
    pi = torch.empty((rows, nc), dtype=torch.int32, device="mps")
    out = torch.empty((rows,), dtype=torch.int32, device="mps")

    limits_h = read_include("limits.h")
    gumbel_h = limits_h + "\n" + read_include("gumbel_splitmix64.h")
    p1 = compile_mps_kernel(
        "metalinfer_sample_gumbel_p1",
        "sample_gumbel_p1.metal",
        input_specs=(("x", dtype_to_msl(l_in.dtype)), ("meta_u", "uint"), ("inv_t", "float")),
        mutable_specs=(("pv", "float"), ("pi", "uint")),
        templates=(("N", "int", vocab), ("NC", "int", nc), ("CH", "int", chunk), ("TG", "int", tg)),
        header=gumbel_h,
    )
    p2 = compile_mps_kernel(
        "metalinfer_argmax_p2",
        "argmax_p2.metal",
        input_specs=(("pv", "float"), ("pi", "uint")),
        mutable_specs=(("out", "uint"),),
        templates=(("NC", "int", nc), ("TG", "int", tg)),
        header=gumbel_h,
    )
    p1(l_in, meta, inv_t, pv, pi, threads=(nc * tg, rows, 1), group_size=(tg, 1, 1))
    p2(pv, pi, out, threads=(tg, rows, 1), group_size=(tg, 1, 1))
    return out.reshape(()) if squeeze else out
