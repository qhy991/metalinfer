"""MLX routing plans and FP4/FP8 projections for shared-weight MoE."""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Optional

import mlx.core as mx

from .device import architecture
from ._loader import compile_kernel, read_gpu_source, read_include


def _check_indices(indices, experts):
    if (indices.ndim not in (1, 2) or not indices.size
            or type(experts) is not int or not 1 <= experts <= 1024):
        raise ValueError("expected 1..1024 experts and a nonempty vector or matrix of expert IDs")
    if indices.dtype not in (mx.uint8, mx.uint16, mx.uint32, mx.uint64,
                             mx.int8, mx.int16, mx.int32, mx.int64):
        raise ValueError("expert IDs must be integers")


def moe_slot_plan_m4(
    expert_indices: mx.array,
    num_experts: int,
    slot_cap: Optional[int] = None,
) -> tuple[mx.array, int]:
    """Pack MoE routing pairs sharing the same expert into M=4 slots on GPU.

    Args:
        expert_indices: ``[R, top_k]`` or flat ``[NP]`` integer expert IDs.
        num_experts: Total experts ``E`` (``<= 1024``).
        slot_cap: Capacity in slots (default ``NP``). If supplied it must fit
            the sum of ceil(hits / 4) across experts for this routing.

    Returns:
        ``(plan, slot_cap)`` where ``plan`` has shape ``[slot_cap, 5]`` U32.
    """
    _check_indices(expert_indices, num_experts)
    idx = expert_indices.reshape(-1).astype(mx.uint32)
    n_pairs = idx.size
    s_cap = n_pairs if slot_cap is None else slot_cap
    if type(s_cap) is not int or s_cap * 4 < n_pairs:
        raise ValueError("slot_cap is too small for the number of routing pairs")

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
            ("SCAP", s_cap),
        ],
        grid=(num_experts, 1, 1),
        threadgroup=(num_experts, 1, 1),
        output_shapes=[(s_cap, 5)],
        output_dtypes=[mx.uint32],
    )[0]
    return plan, s_cap


def _route(indices, experts, top_k, plan=None, slot_cap=None, *, direct=False):
    _check_indices(indices, experts)
    if indices.ndim != 2 or type(top_k) is not int or top_k != indices.shape[1]:
        raise ValueError("expected expert_indices [rows, top_k]")
    if direct:
        return indices.reshape(-1).astype(mx.uint32)
    if plan is not None:
        if (plan.ndim != 2 or plan.shape[1] != 5 or plan.dtype != mx.uint32
                or plan.shape[0] * 4 < indices.size):
            raise ValueError("expected a uint32 M=4 plan [capacity, 5] with room for every pair")
        return plan
    if slot_cap is None:
        # Every occupied expert costs one slot. Each additional slot needs
        # four more hits. No device-to-host read of the routing IDs.
        occupied = min(indices.size, experts)
        slot_cap = occupied + (indices.size - occupied) // 4
    return moe_slot_plan_m4(indices, experts, slot_cap)[0]


@lru_cache(maxsize=4)
def _kernel(swiglu, affine=False):
    if affine:
        name = "moe_affine_q4_swiglu" if swiglu else "moe_affine_q4_down"
        inputs = (("w", "scales", "biases", "x", "plan", "gcap", "ucap") if swiglu
                  else ("w", "scales", "biases", "act", "plan"))
    else:
        name = "moe_slot_m4_qmv_swiglu" if swiglu else "moe_slot_m4_qmv"
        extra = ("gs", "c", "gcap", "ucap") if swiglu else ()
        inputs = ("w", "scales", "x", "plan", *extra)
    return compile_kernel(
        "metalinfer_" + name, inputs,
        ("act" if swiglu else "y",), read_gpu_source(name + ".metal"),
        header=read_include("moe_slot_m4_lut.h") + "\n" + read_include("moe_slot_m4.h"),
    )


@lru_cache(maxsize=32)
def _caps(gate_cap, up_cap, scale_const):
    if (not all(math.isfinite(v) for v in (gate_cap, up_cap, scale_const))
            or min(gate_cap, up_cap) <= 0):
        raise ValueError("expected positive finite gate and up caps and a finite scale")
    return tuple(mx.array([v], dtype=mx.float32) for v in (gate_cap, up_cap, scale_const))


def _project(x, w, scales, route, experts, rows, top_k, bits, group_size,
             *, caps=None, expert_scales=None, fused_dot=None, biases=None):
    affine = biases is not None
    if affine:
        if ((bits, group_size) != (4, 64) or x.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16
                or biases.shape != scales.shape or expert_scales is not None or fused_dot is not None):
            raise ValueError("affine Q4 expects BF16 inputs, scales and biases, group_size=64 and no global scale")
    elif (bits, group_size) not in ((4, 16), (4, 32), (8, 32)):
        raise ValueError("expected nvfp4, mxfp4 or mxfp8 quantization")
    if w.ndim != 3 or w.dtype != mx.uint32 or w.shape[0] != experts or min(w.shape) < 1:
        raise ValueError("expected nonempty uint32 weights [experts, OUT, packed_K]")
    n_out, k = w.shape[1], w.shape[2] * (32 // bits)
    if (k % group_size or scales.dtype != (mx.bfloat16 if affine else mx.uint8)
            or scales.shape != (experts, n_out, k // group_size)):
        raise ValueError("incompatible quantized weights or scales for M=4 projections")
    swiglu = caps is not None
    if x.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError("expected floating-point activations")
    if x.shape == (rows, k):
        x_per = 1
    elif not swiglu and x.shape in ((rows, top_k, k), (rows * top_k, k)):
        x = x.reshape(rows * top_k, k)
        x_per = top_k
    else:
        raise ValueError(f"unsupported x shape {x.shape} for rows={rows}, top_k={top_k}, K={k}")

    args = [w, scales, biases, x, route] if affine else [w, scales, x, route]
    template = [
        ("IN", k), ("OUT", n_out), ("TOPK", top_k), ("DIRECT", route.ndim == 1),
        ("FAST", k % (64 * (32 // bits)) == 0),
    ]
    if not affine:
        if fused_dot is None:
            fused_dot = (route.ndim == 2 and rows in (6, 8, 12, 16) and top_k == 8
                         and x.dtype == mx.bfloat16 and (bits, group_size) == (4, 16)
                         and (k, n_out) in ((4608, 4608), (2304, 4608))
                         and mx.__version__ == "0.32.5" and architecture() == "applegpu_g17d")
        if type(fused_dot) is not bool:
            raise ValueError("fused_dot must be True, False or None")
        template.extend([("T", x.dtype), ("BITS", bits), ("GS", group_size), ("XPER", x_per),
                         ("FUSED_DOT", fused_dot)])
    if swiglu:
        if n_out % 2:
            raise ValueError("expected interleaved gate and up pairs")
        if expert_scales is not None and expert_scales.shape != (experts,):
            raise ValueError("expected one scale per expert")
        gcap, ucap, multiplier = caps
        if not affine:
            gs = gcap if expert_scales is None else expert_scales.astype(mx.float32)
            args.extend([gs, multiplier])
            template.append(("HAS_S", expert_scales is not None))
        args.extend([gcap, ucap])

    result = _kernel(swiglu, affine)(
        inputs=args, template=template, grid=(32, ((n_out + 1) // 2) * route.shape[0], 1),
        threadgroup=(32, 4, 1), output_shapes=[(rows * top_k, n_out // 2 if swiglu else n_out)],
        output_dtypes=[x.dtype],
    )[0]
    return result if swiglu else result.reshape(rows, top_k, 1, n_out)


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
    route = _route(expert_indices, num_experts, top_k, plan, slot_cap)
    return _project(x, w, scales, route, num_experts, expert_indices.shape[0], top_k, bits, group_size)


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
    route = _route(expert_indices, num_experts, top_k, plan, slot_cap)
    return _project(x, w, scales, route, num_experts, expert_indices.shape[0], top_k, bits, group_size,
                    caps=_caps(gate_cap, up_cap, scale_const), expert_scales=expert_scales)


def moe_m4_swiglu_down(
    x: mx.array,
    gate_up: mx.array,
    gate_up_scales: mx.array,
    down: mx.array,
    down_scales: mx.array,
    expert_indices: mx.array,
    *,
    bits: int = 4,
    group_size: int = 16,
    gate_cap: float = 10.0,
    up_cap: float = 10.0,
    expert_scales: Optional[mx.array] = None,
    scale_const: float = 1.0,
    routing: str = "shared",
    fused_dot: bool | None = None,
    gate_up_biases: mx.array | None = None,
    down_biases: mx.array | None = None,
) -> mx.array:
    """Apply interleaved gate/up, capped SwiGLU and down using one shared route.

    Returns [rows, top_k, 1, down_width] before weighting or combining experts.
    Weights use the same quantization format and expert order for both stages.
    Use ``routing="direct"`` to skip slot planning when expert sharing is
    unlikely. Both modes accept repeated expert IDs and preserve pair order.
    For FP4 weights and BF16 or FP16 activations, fused_dot controls FMA
    inside four-product sums. The default selects measured shapes only.
    For affine Q4 use group_size=64 and supply both BF16 bias tensors.
    Each bias tensor matches the corresponding per-group scale tensor.
    """
    if expert_indices.ndim != 2 or gate_up.ndim != 3:
        raise ValueError("expected expert_indices [rows, top_k] and gate/up weights [experts, OUT, K]")
    if routing not in ("shared", "direct"):
        raise ValueError("routing must be 'shared' or 'direct'")
    if (gate_up_biases is None) != (down_biases is None):
        raise ValueError("affine Q4 requires both gate_up_biases and down_biases")
    if gate_up_biases is not None and scale_const != 1.0:
        raise ValueError("affine Q4 has no global scale multiplier")
    experts = gate_up.shape[0]
    rows, top_k = expert_indices.shape
    route = _route(expert_indices, experts, top_k, direct=routing == "direct")
    args = (route, experts, rows, top_k, bits, group_size)
    act = _project(x, gate_up, gate_up_scales, *args, fused_dot=fused_dot, biases=gate_up_biases,
                   caps=_caps(gate_cap, up_cap, scale_const), expert_scales=expert_scales)
    return _project(act, down, down_scales, *args, fused_dot=fused_dot, biases=down_biases)


@lru_cache(maxsize=4)
def _block_kernel(swiglu, fp8):
    name = ("block_fp8" if fp8 else "bf16_moe") + ("_swiglu" if swiglu else "_down")
    if swiglu:
        inputs = ("x", "ids", "gate", "gate_scales", "up", "up_scales") if fp8 else ("x", "ids", "gate", "up")
    else:
        inputs = ("act", "ids", "down", "down_scales") if fp8 else ("act", "ids", "down")
    return compile_kernel(
        "metalinfer_" + name, inputs, ("act" if swiglu else "y",), read_gpu_source(name + ".metal"),
        header="\n".join(read_include(h) for h in ("moe_slot_m4_lut.h", "bf16_math.h", "expert_gemv.h")),
    )


def _block_project(x, ids, w, scales, *up, tile, plan=None, vectorized=False):
    rows, top_k = ids.shape
    _, n, k = w.shape
    shape = (rows * top_k, n) if up else (rows, top_k, 1, n)
    route = ids if plan is None else plan
    slots = ids.size if plan is None else plan.shape[0]
    inputs = [x, route, w, *up] if scales is None else [x, route, w, scales, *up]
    return _block_kernel(bool(up), scales is not None)(
        inputs=inputs,
        template=[("IN", k), ("OUT", n), ("TOPK", top_k), ("TM", tile), ("DIRECT", plan is None)]
                 + ([("VECTORIZED", vectorized)] if scales is not None else []),
        grid=(32, n // tile, slots), threadgroup=(32, 4, 1),
        output_shapes=[shape], output_dtypes=[mx.bfloat16],
    )[0]


def _expert_route(x, gate, up, down, expert_indices, routing):
    if x.ndim != 2 or x.dtype != mx.bfloat16 or gate.ndim != 3:
        raise ValueError("expected BF16 inputs [rows, K] and gate [experts, H, K]")
    experts, hidden, width = gate.shape
    _check_indices(expert_indices, experts)
    if (expert_indices.ndim != 2 or x.shape != (expert_indices.shape[0], width)
            or min(hidden, width) < 1 or hidden % 128 or width % 128):
        raise ValueError("expected indices [rows, top_k] and positive K and H divisible by 128")
    if up.shape != gate.shape or down.shape != (experts, width, hidden):
        raise ValueError("expected same-shape gate and up, and down [experts, K, H]")
    if routing not in ("shared", "direct"):
        raise ValueError("routing must be 'shared' or 'direct'")
    ids = expert_indices.astype(mx.uint32)
    return ids, None if routing == "direct" else _route(ids, experts, ids.shape[1])


def _shared_expert_bank(gate, ids, experts, top_k):
    # See the full-bank comparisons under evidence/checkpoints.md. Avoid
    # a GPU-to-host read of the route IDs to guess how often they repeat.
    return (gate.shape == (experts, 512, 2048) and ids.shape == (8, top_k)
            and mx.__version__ == "0.32.5" and architecture() == "applegpu_g17d")


def bf16_swiglu_down(
    x: mx.array, gate: mx.array, up: mx.array, down: mx.array, expert_indices: mx.array,
    *, routing: str = "auto",
) -> mx.array:
    """Routed BF16 SwiGLU and down projections with separate weight banks.

    Provide x [rows,K], gate and up [experts,H,K], down [experts,K,H] and
    IDs [rows,top_k] in [0,experts). K and H are multiples of 128. Shared
    routing groups up to four hits per expert. Auto uses it for the
    measured 8-row MiniCPM5 bank on M5 Ultra and runs direct otherwise.
    Returns [rows,top_k,1,K].
    """
    if routing == "auto":
        routing = "shared" if _shared_expert_bank(gate, expert_indices, 160, 16) else "direct"
    ids, plan = _expert_route(x, gate, up, down, expert_indices, routing)
    if any(w.dtype != mx.bfloat16 for w in (gate, up, down)):
        raise ValueError("expected BF16 expert weights")
    act = _block_project(x, ids, gate, None, up, tile=2, plan=plan)
    return _block_project(act, ids, down, None, tile=4, plan=plan)


def block_fp8_swiglu_down(
    x: mx.array, gate: mx.array, gate_scales: mx.array, up: mx.array, up_scales: mx.array,
    down: mx.array, down_scales: mx.array, expert_indices: mx.array, *, routing: str = "auto",
    vectorized: bool | None = None,
) -> mx.array:
    """Selected E4M3 expert projections with one FP32 scale per 128 × 128 block.

    Inputs are BF16 [rows, K], integer expert IDs [rows, top_k], raw U8
    gate/up weights [experts, H, K] and down weights [experts, K, H].
    Each scale tensor has shape [experts, out/128, in/128]. IDs must be
    in [0, experts). Returns BF16 [rows, top_k, 1, K] before weighting.
    Weights round to BF16 after scaling. No converted weight copy is needed.
    Use shared routing to reuse the weights for up to four expert hits.
    Auto selects shared routing and four-code decoding for the measured
    Qwen4 bank with eight rows on M5 Ultra. Otherwise it uses direct
    routing. Explicit routing uses scalar decoding by default. Set
    vectorized to True or False to override the decoder.
    """
    grouped = routing == "auto" and _shared_expert_bank(gate, expert_indices, 256, 8)
    if routing == "auto":
        routing = "shared" if grouped else "direct"
    if vectorized is None:
        vectorized = grouped
    elif type(vectorized) is not bool:
        raise ValueError("vectorized must be a boolean or None")
    ids, plan = _expert_route(x, gate, up, down, expert_indices, routing)
    for w, s in ((gate, gate_scales), (up, up_scales), (down, down_scales)):
        if (w.dtype != mx.uint8 or s.dtype != mx.float32
                or s.shape != (w.shape[0], w.shape[1] // 128, w.shape[2] // 128)):
            raise ValueError("expected raw E4M3 bytes and FP32 scales [experts, out/128, in/128]")
    act = _block_project(x, ids, gate, gate_scales, up, up_scales, tile=2, plan=plan, vectorized=vectorized)
    return _block_project(act, ids, down, down_scales, tile=4, plan=plan, vectorized=vectorized)
