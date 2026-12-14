"""Short depthwise convolution for MLX. History always stores FP32 inputs, not outputs."""

from __future__ import annotations

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source


_NO_FMA = "#pragma clang fp contract(off)\n"


def _history(inputs, state):
    if (inputs.ndim != 3 or inputs.shape[0] != 1 or not inputs.size or len(state) != 3
            or any(row.shape != (1, 1, inputs.shape[2]) or row.dtype != mx.float32 for row in state)):
        raise ValueError("expected [1, length, channels] inputs and three FP32 history rows")
    return [mx.contiguous(row.reshape(-1)) for row in state]


def _taps(inputs, weights, dynamic, heads):
    batch, length, channels = inputs.shape
    if batch != 1 or not inputs.size or weights.ndim != 2:
        raise ValueError("short convolution requires nonempty [1, length, channels] inputs and 2D taps")
    if dynamic is None:
        if weights.shape[0] != channels:
            raise ValueError("static taps must have shape [channels, taps]")
        return weights.shape[1], ("TW", weights.dtype)
    taps = weights.shape[0]
    if (weights.shape[1] != channels or heads < 1 or channels % heads
            or dynamic.shape != (1, length, heads * taps)):
        raise ValueError("expected [taps, channels] weights and [1, length, heads * taps] dynamic taps")
    return taps, ("D", channels // heads)


def window(inputs: mx.array, state: tuple) -> mx.array:
    """Prepend three history rows to a strided input chunk."""
    history = _history(inputs, state)
    _, length, channels = inputs.shape
    kernel = compile_kernel(
        "metalinfer_conv_window", ("s0", "s1", "s2", "x"), ("out",),
        read_gpu_source("conv_window.metal"), ensure_row_contiguous=False,
    )
    return kernel(
        inputs=[*history, inputs], template=[("C", channels)], grid=(channels, length + 3, 1),
        threadgroup=(min(256, channels), 1, 1), output_shapes=[(1, length + 3, channels)],
        output_dtypes=[mx.float32],
    )[0]


def prefill(inputs: mx.array, weights: mx.array, state: mx.array, scale: float, *,
            dynamic: mx.array | None = None, heads: int = 1):
    """Return the convolved chunk and its final taps-1 input rows, oldest first."""
    taps, layout = _taps(inputs, weights, dynamic, heads)
    _, length, channels = inputs.shape
    if (taps < 2 or length < taps - 1 or state.shape != (1, taps - 1, channels)
            or state.dtype != mx.float32):
        raise ValueError("prefill requires taps-1 FP32 history rows and at least that many input rows")
    if dynamic is None:
        variant = "static"
        names = ("x", "w", "state", "scale")
        values = [inputs, weights]
    else:
        variant = "dynamic"
        names = ("x", "dyn", "sw", "state", "scale")
        values = [inputs, dynamic, weights]
    kernel = compile_kernel(
        f"metalinfer_prefill_{variant}_conv", names, ("out", "nstate"),
        read_gpu_source(f"prefill_{variant}_conv.metal"), header=_NO_FMA, ensure_row_contiguous=False,
    )
    return kernel(
        inputs=[*values, state, mx.array([scale], dtype=mx.float32)],
        template=[("C", channels), ("K", taps), layout, ("TO", inputs.dtype)],
        grid=(channels, length, 1), threadgroup=(min(256, channels), 1, 1),
        output_shapes=[inputs.shape, state.shape], output_dtypes=[inputs.dtype, mx.float32],
    )


def decode(inputs: mx.array, weights: mx.array, state: tuple, scale: float, *,
           dynamic: mx.array | None = None, heads: int = 1, hidden: mx.array | None = None,
           boundary: bool = False, residual: mx.array | None = None, out_dtype=None):
    """Return the output and full FP32 window. After accepting r tokens retain window[:, r:r+3]."""
    taps, layout = _taps(inputs, weights, dynamic, heads)
    _, length, channels = inputs.shape
    if taps != 4 or length > 8:
        raise ValueError("decode requires four taps and one to eight input rows")
    if hidden is not None and residual is not None:
        raise ValueError("choose either the hidden-state or residual epilogue")
    names = ("s0", "s1", "s2", "x", "w", "scale")
    values = [*_history(inputs, state), inputs, weights, mx.array([scale], dtype=mx.float32)]
    template = [("C", channels), ("K", taps), ("TO", inputs.dtype), layout]
    if dynamic is not None:
        names += ("dyn",)
        values.append(dynamic)
    if hidden is not None:
        if hidden.shape != inputs.shape:
            raise ValueError("hidden state must match the input shape")
        mode, dtype = 1, mx.float32
        names += ("h",)
        values.append(hidden)
        template.append(("BOUNDARY", bool(boundary)))
    elif residual is not None:
        if residual.shape != inputs.shape or residual.dtype != mx.float32 or out_dtype is None:
            raise ValueError("expected a matching FP32 residual and output dtype")
        mode, dtype = 2, out_dtype
        names += ("res",)
        values.append(mx.contiguous(residual))
        template.append(("TH", dtype))
    else:
        mode, dtype = 0, inputs.dtype
    has_dynamic = int(dynamic is not None)
    kernel = compile_kernel(
        f"metalinfer_conv_fused_{has_dynamic}_{mode}", names, ("out", "xp"),
        read_gpu_source("conv_fused.metal"),
        header=f"{_NO_FMA}#define DYN {has_dynamic}\n#define MODE {mode}\n", ensure_row_contiguous=False,
    )
    output, history = kernel(
        inputs=values, template=template, grid=(channels, length, 1),
        threadgroup=(min(256, channels), 1, 1), output_shapes=[inputs.shape, (1, length + 3, channels)],
        output_dtypes=[dtype, mx.float32],
    )
    return output, history
