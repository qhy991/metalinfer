"""MLX projections and message mixing for looped transformer layers."""

from __future__ import annotations

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source, read_include


def can_pack(weights: mx.array) -> bool:
    return (weights.ndim == 3 and weights.dtype == mx.bfloat16 and min(weights.shape) > 0
            and weights.shape[1] % 384 == 0 and weights.shape[2] % 8 == 0)


def pack_weight(weights: mx.array) -> mx.array:
    """Group eight BF16 values per lane without changing their bits."""
    if not can_pack(weights):
        raise ValueError("expected BF16 [batch, 384*k, 8*n] weights")
    batch, width, columns = weights.shape
    tiles = weights.reshape(batch, width // 64, 2, 8, 4, columns // 4, 4)
    packed = mx.contiguous(tiles.transpose(0, 5, 1, 3, 6, 2, 4))
    return packed.reshape(batch, columns // 4, width // 64, 32, 8).view(mx.uint32)


def _geometry(inputs, weights, columns):
    batch, rows, width = inputs.shape
    if (not 1 <= rows <= 16 or not batch or not width or width % 32 or not columns or columns % 4
            or inputs.dtype != mx.float32 or weights.dtype != mx.bfloat16
            or weights.ndim != 3 or weights.shape[:2] != (batch, width)):
        raise ValueError("expected tiled FP32 [batch, rows, K] and BF16 [batch, K, N] projections")
    unroll = 8
    while (width // 32) % unroll:
        unroll //= 2
    groups = columns // 4
    per_group = 4 if groups % 4 == 0 else (2 if groups % 2 == 0 else 1)
    return unroll, per_group, groups


def project(inputs: mx.array, weights: mx.array, *, paired: bool = False, packed: mx.array | None = None):
    """Compute batched GEMV. Paired output sums consecutive batches and rounds through BF16."""
    batch, rows, width = inputs.shape
    columns = weights.shape[-1]
    unroll, per_group, groups = _geometry(inputs, weights, columns)
    if paired and batch % 2:
        raise ValueError("paired projections require an even batch count")
    if packed is not None:
        if (not paired or not can_pack(weights) or packed.dtype != mx.uint32
                or packed.shape != (batch, columns // 4, width // 64, 32, 4)):
            raise ValueError("packed projections require matching pack_weight output and paired=True")
        variant, unroll, per_group = "down_perm", 6, 2
        weights = packed
    else:
        variant = "down" if paired else "gemv_t"
    kernel = compile_kernel(f"metalinfer_loopmix_{variant}", ("mat", "vec"), ("out",),
                            read_gpu_source(f"loopmix_{variant}.metal"))
    threads, slices = (64, batch // 2) if paired else (32, batch)
    return kernel(
        inputs=[weights, inputs],
        template=[("R", rows), ("K", width), ("N", columns), ("U", unroll), ("TN", 1), ("SGS", per_group)],
        grid=(groups * threads, slices * rows, 1), threadgroup=(threads * per_group, 1, 1),
        output_shapes=[(slices, rows, columns)], output_dtypes=[mx.float32],
    )[0]


def _mix_shape(inputs, message):
    count, batch, length, width = inputs.shape
    if (not inputs.size or inputs.shape != message.shape or inputs.dtype != mx.float32
            or message.dtype != mx.float32 or inputs.size >= 1 << 29):
        raise ValueError("expected matching FP32 [count, batch, length, width] inputs and messages")
    return count, batch * length, width


def gates_mix(low: mx.array, weights: mx.array, inputs: mx.array, message: mx.array, *, sgs=None):
    """Project gain and forget gates and mix strided inputs in the same dispatch."""
    count, rows, width = _mix_shape(inputs, message)
    unroll, per_group, groups = _geometry(low, weights, width)
    if low.shape[:2] != (count, rows) or weights.shape[-1] != 2 * width:
        raise ValueError("gate projection must supply gain and forget for every input")
    if sgs is not None and 1 <= sgs <= 16 and groups % sgs == 0:
        per_group = sgs
    kernel = compile_kernel("metalinfer_loopmix_gates", ("mat", "vec", "x", "msg"), ("out",),
                            read_gpu_source("loopmix_gates.metal"), ensure_row_contiguous=False)
    return kernel(
        inputs=[weights, low, inputs, message],
        template=[("R", rows), ("K", low.shape[2]), ("N", 2 * width), ("HH", width),
                  ("U", unroll), ("TN", 1), ("SGS", per_group)],
        grid=(groups * 64, count * rows, 1), threadgroup=(64 * per_group, 1, 1),
        output_shapes=[inputs.shape], output_dtypes=[mx.float32],
    )[0]


def _rms_threads(width):
    if width > 4096:
        raise ValueError("LoopMix RMS supports widths up to 4096")
    return 32 * ((width + 127) // 128)


def prefill_head(inputs: mx.array, message: mx.array, eps: float = 1e-6, *,
                 optimized: bool = False, dedup_x: bool = False):
    """Normalize and interleave inputs and messages. Only deduplicate identical input slices."""
    count, rows, width = _mix_shape(inputs, message)
    threads = _rms_threads(width)
    variant = "prefill_mix_head_opt" if optimized else "prefill_mix_head"
    dedup = bool(optimized and dedup_x and count > 1)
    slots = count + 1 if dedup else 2 * count
    template = [("D", width), ("TB", mx.bfloat16)]
    if optimized:
        template.append(("DEDUP_X", dedup))
    kernel = compile_kernel(f"metalinfer_{variant}", ("x", "msg", "eps"), ("out",),
                            read_gpu_source(f"{variant}.metal"), ensure_row_contiguous=False)
    return kernel(
        inputs=[inputs, message, mx.array([eps], dtype=mx.float32)], template=template,
        grid=(slots * rows * threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(2 * count, rows, width)], output_dtypes=[mx.float32],
    )[0]


def prefill_tail(gates: mx.array, inputs: mx.array, message: mx.array, *,
                 norm_weights: tuple = (), eps: float = 1e-6, out_dtype=mx.float32):
    """Mix the messages, optionally applying one shared RMS weight or three separate weights."""
    count, rows, width = _mix_shape(inputs, message)
    if gates.shape != (count, rows, 2 * width) or gates.dtype != mx.float32:
        raise ValueError("expected FP32 gain and forget gates of shape [count, rows, 2 * width]")
    names = ("gates", "x", "msg")
    values = [gates, inputs, message]
    if norm_weights:
        if (len(norm_weights) != 1 and not (len(norm_weights) == count == 3)) or any(
            weight.shape != (width,) or weight.dtype != norm_weights[0].dtype for weight in norm_weights
        ):
            raise ValueError("expected one shared RMS vector or three matching per-slice vectors")
        threads = _rms_threads(width)
        multi = len(norm_weights) == 3
        names += ("w0", "w1", "w2", "eps")
        values.extend(norm_weights if multi else norm_weights * 3)
        values.append(mx.array([eps], dtype=mx.float32))
        variant, header = "prefill_mix_tail_rms", read_include("mix_tail_rms.h")
        template = [("D", width), ("TW", norm_weights[0].dtype), ("TO", out_dtype), ("MULTI_W", multi)]
        grid = (count * rows * threads, 1, 1)
    else:
        if out_dtype != mx.float32:
            raise ValueError("the unnormalized tail returns FP32")
        threads = min(256, width)
        variant, header = "prefill_mix_tail", "#pragma clang fp contract(off)\n"
        template = [("H", width)]
        grid = (width, rows, count)
    kernel = compile_kernel(f"metalinfer_{variant}", names, ("out",), read_gpu_source(f"{variant}.metal"),
                            header=header, ensure_row_contiguous=False)
    return kernel(inputs=values, template=template, grid=grid, threadgroup=(threads, 1, 1),
                  output_shapes=[inputs.shape], output_dtypes=[out_dtype])[0]
