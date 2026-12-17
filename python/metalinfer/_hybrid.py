"""MLX operators for four-stream hyper-connections and routing."""
from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx
import mlx.nn as nn

from ._loader import compile_kernel, read_gpu_source, read_include
from .device import architecture


@lru_cache(maxsize=1)
def _hyper_kernels():
    math_header = read_include("bf16_math.h")
    return (
        compile_kernel("metalinfer_hyper_norm", ("x", "scale", "eps"), ("normed",),
                       read_gpu_source("hyper_norm.metal")),
        compile_kernel("metalinfer_hyper_down_act", ("normed", "down", "inject"), ("a", "gate"),
                       read_gpu_source("hyper_down_act.metal"), header=math_header),
        compile_kernel("metalinfer_hyper_up_mix", ("a", "up", "normed"), ("mixed",),
                       read_gpu_source("hyper_up_mix.metal"), header=math_header),
        compile_kernel("metalinfer_hyper_add_norm", ("x", "scale", "eps", "branch", "gates"),
                       ("normed", "residual"), read_gpu_source("hyper_norm.metal"),
                       header="#define MI_HYPER_INJECT 1\n"),
    )


@lru_cache(maxsize=8)
def _epsilon(value):
    return mx.array([value], mx.float32)


def _up_mix_mpp(a, up, normed):
    rows = a.size // 256
    bm, bn, bk, sg = 64, 64, 256, 4
    kernel = compile_kernel(
        "metalinfer_hyper_up_mix_mpp", ("a", "up", "normed"), ("mixed",),
        read_gpu_source("hyper_up_mix_mpp.metal"),
        header=read_include("metal_tensor_mpp.h") + "\n" + read_include("bf16_math.h"),
    )
    return kernel(
        inputs=[a, up, normed],
        template=[("M", rows), ("BM", bm), ("BN", bn), ("BK", bk), ("SG", sg)],
        grid=(sg * 32 * (2048 // bn), rows // bm, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(*a.shape[:-1], 2048)], output_dtypes=[a.dtype],
    )[0]


@mx.compile
def _prefill_mix(normed, down, inject, up, mpp):
    a = nn.silu((normed @ down.T) * 0.25)
    gate = 2 * mx.sigmoid((normed @ inject.T) * 0.25)
    if mpp:
        return _up_mix_mpp(a, up, normed), gate
    p = mx.split(mx.sigmoid(a @ up.T) * normed, 4, axis=-1)
    return (p[0] + p[1] + p[2] + p[3]) * 0.25, gate


def hyper_read(
    x: mx.array, scale: mx.array, down: mx.array, inject: mx.array, up: mx.array,
    *, eps: float = 1e-6, implementation: str = "auto",
) -> tuple[mx.array, mx.array]:
    """Read BF16 rows of four 2048-wide streams packed along the last axis.

    Supply a precomputed FP32 scale [8192] (1 + the stored weight), BF16
    down [256,8192], inject [4,8192] and up [8192,256]. Returns the mixed
    vector [...,2048] and four injection gates [...,4] in BF16.

    For prefill, auto fuses the up projection and mixing on qualified
    Metal 4 shapes. Use matmul to keep the MLX projection. A single row
    always uses the dedicated vector kernels.
    """
    _, mixed, gate = _read(x, scale, down, inject, up, eps, implementation, None)
    return mixed, gate


def hyper_add_read(
    x: mx.array, branch: mx.array, gates: mx.array, scale: mx.array,
    down: mx.array, inject: mx.array, up: mx.array, *,
    eps: float = 1e-6, implementation: str = "auto",
) -> tuple[mx.array, mx.array, mx.array]:
    """Inject a BF16 branch into four streams, then read with the next weights.

    For residual x [...,8192], pass branch [...,2048] and gates [...,4].
    Returns the updated residual and both outputs of hyper_read. The
    weighted branch rounds to BF16 before addition.
    """
    return _read(x, scale, down, inject, up, eps, implementation, (branch, gates))


def _read(x, scale, down, inject, up, eps, implementation, update):
    if not x.ndim or not x.size or x.shape[-1] != 8192 or x.dtype != mx.bfloat16:
        raise ValueError("expected nonempty BF16 inputs of width 8192")
    if scale.shape != (8192,) or scale.dtype != mx.float32:
        raise ValueError("expected an FP32 scale [8192]")
    if ((down.shape, inject.shape, up.shape) != ((256, 8192), (4, 8192), (8192, 256))
            or any(w.dtype != mx.bfloat16 for w in (down, inject, up))):
        raise ValueError("expected BF16 matrices down [256,8192], inject [4,8192], up [8192,256]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    norm, project, mix, add_norm = _hyper_kernels()
    batch = x.shape[:-1]
    rows = x.size // 8192
    if implementation not in ("matmul", "mpp", "auto"):
        raise ValueError("expected auto, matmul or mpp")
    # MLX uses a different accumulation order for short matrices. A full
    # 64-row tile alone does not establish BF16 parity with its matmul.
    mpp = (rows in (128, 256, 512, 1024, 2048, 4096) and mx.__version__ == "0.32.5"
           and mx.default_device() == mx.gpu and architecture() == "applegpu_g17d")
    if implementation == "mpp" and not mpp:
        raise ValueError("mpp requires MLX 0.32.5 on applegpu_g17d and 128..4096 power-of-two rows")
    template = [("T", mx.bfloat16), ("GROUPS", 4)]
    inputs = [x, scale, _epsilon(eps)]
    if update is not None:
        branch, gates = update
        if (branch.shape != batch + (2048,) or gates.shape != batch + (4,)
                or branch.dtype != x.dtype or gates.dtype != x.dtype):
            raise ValueError("expected matching BF16 branch [...,2048] and gates [...,4]")
        inputs.extend(update)
        norm = add_norm
    outputs = 1 if update is None else 2
    result = norm(
        inputs=inputs, template=[("T", mx.bfloat16)],
        grid=(512 * 4, rows, 1), threadgroup=(512, 1, 1),
        output_shapes=[x.shape] * outputs, output_dtypes=[mx.bfloat16] * outputs,
    )
    normed = result[0]
    residual = x if update is None else result[1]
    if rows > 1:
        return residual, *_prefill_mix(normed, down, inject, up, mpp and implementation != "matmul")
    a, gate = project(
        inputs=[normed, down, inject], template=template + [("DOWN_ROWS", 256), ("OUT_N", 260)],
        grid=(256 * 65, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[batch + (256,), batch + (4,)], output_dtypes=[mx.bfloat16] * 2,
    )
    mixed = mix(
        inputs=[a, up, normed], template=template + [("WIDTH", 2048), ("LOWRANK", 256)],
        grid=(256 * 128, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[batch + (2048,)], output_dtypes=[mx.bfloat16],
    )[0]
    return residual, mixed, gate


def _router_shape(logits, top_k):
    if (logits.ndim != 2 or not logits.size or logits.shape[1] > 1024
            or logits.dtype not in (mx.float32, mx.bfloat16, mx.float16)):
        raise ValueError("expected floating-point logits [rows, experts] with 1..1024 experts")
    rows, experts = logits.shape
    if type(top_k) is not int or not 1 <= top_k <= min(32, experts):
        raise ValueError("expected 1 <= top_k <= min(32, experts)")
    return rows, experts


def moe_combine_shared(
    outputs: mx.array, scores: mx.array, shared: mx.array, gate_logits: mx.array | None = None,
) -> mx.array:
    """Weight 8 or 16 BF16 routes in FP32, then add a BF16 shared expert.

    The input rows have width 2048. Optional BF16 logits [rows, 1] apply
    a sigmoid gate to the shared branch before the final BF16 addition.
    """
    if (scores.ndim != 2 or not scores.size or scores.shape[1] not in (8, 16)
            or scores.dtype not in (mx.bfloat16, mx.float32)):
        raise ValueError("expected BF16 or FP32 scores [rows, 8 or 16]")
    rows, k = scores.shape
    if (outputs.shape not in ((rows, k, 2048), (rows, k, 1, 2048))
            or shared.shape != (rows, 2048) or outputs.dtype != mx.bfloat16
            or shared.dtype != mx.bfloat16):
        raise ValueError("expected matching BF16 expert and shared rows of width 2048")
    gated = gate_logits is not None
    if gated and (gate_logits.shape != (rows, 1) or gate_logits.dtype != mx.bfloat16):
        raise ValueError("expected BF16 shared gate logits [rows, 1]")
    kernel = compile_kernel(
        "metalinfer_moe_combine_shared", ("experts", "scores", "shared", "logits"), ("out",),
        read_gpu_source("moe_combine_shared.metal"), header=read_include("bf16_math.h"),
    )
    return kernel(
        inputs=[outputs, scores, shared, gate_logits if gated else shared],
        template=[("K", k), ("GATED", gated)],
        grid=(512, rows, 1), threadgroup=(128, 1, 1),
        output_shapes=[shared.shape], output_dtypes=[mx.bfloat16],
    )[0]


def moe_router_softmax_topk(logits: mx.array, top_k: int) -> tuple[mx.array, mx.array]:
    """Select finite logits [rows, experts], then normalize over the top k.

    Returns U32 indices in descending logit order (ties by smaller expert
    ID) and BF16 weights of shape [rows, top_k]. Softmax runs in FP32.
    """
    rows, experts = _router_shape(logits, top_k)
    kernel = compile_kernel(
        "metalinfer_moe_router_softmax_topk", ("logits",), ("indices", "scores"),
        read_gpu_source("moe_router_softmax_topk.metal"),
        header=read_include("router_topk.h"),
    )
    ids, weights = kernel(
        inputs=[logits], template=[("NE", experts), ("K", top_k)],
        grid=(32, rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, top_k)] * 2, output_dtypes=[mx.uint32, mx.bfloat16],
    )
    return ids, weights


def moe_router_sigmoid_topk(
    logits: mx.array, correction: mx.array, top_k: int, *, scale: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Route finite [rows, experts] logits with a per-expert FP32 correction.

    Rank by sigmoid(logit) + correction, breaking ties by lower expert
    ID. Normalize the original sigmoid values over the selected experts
    and multiply by scale. Return U32 IDs and FP32 weights [rows, top_k].
    """
    rows, experts = _router_shape(logits, top_k)
    if correction.shape != (experts,) or correction.dtype != mx.float32:
        raise ValueError("expected a finite FP32 correction per expert")
    if not math.isfinite(scale) or scale <= 0 or scale > mx.finfo(mx.float32).max:
        raise ValueError("expected a finite positive FP32 scale")
    kernel = compile_kernel(
        "metalinfer_moe_router_sigmoid_topk", ("logits", "correction", "scale"), ("indices", "scores"),
        read_gpu_source("moe_router_sigmoid_topk.metal"), header=read_include("router_topk.h"),
    )
    return tuple(kernel(
        inputs=[logits, correction, mx.array([scale], mx.float32)],
        template=[("NE", experts), ("K", top_k)],
        grid=(32, rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, top_k)] * 2, output_dtypes=[mx.uint32, mx.float32],
    ))
