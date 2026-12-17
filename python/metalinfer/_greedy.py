"""Prepared, ID-only BF16 output projection for single-token decoding."""
from __future__ import annotations

import mlx.core as mx

from .device import architecture
from ._loader import compile_kernel, read_gpu_source, read_include

# Vocabulary projections measured on local MLX-LM and Qwen4 checkpoints.
_LAYOUTS = {
    (248320, 1024), (248100, 1024), (151936, 1024),
    (130560, 2048), (151936, 2048), (248320, 2048),
}


def _kernel(name, inputs, outputs, header=None, *, atomic=False):
    return compile_kernel(
        "metalinfer_" + name, inputs, outputs, read_gpu_source(name + ".metal"),
        header=read_include(header) if header else "", atomic_outputs=atomic,
    )


def _pack(weight, bits):
    # Reconstruct the affine weights in FP32. BF16 dequantization would
    # round away some of the very residuals we need to bound.
    q, scales, biases = mx.quantize(weight, group_size=64, bits=bits)
    shape = (*scales.shape, 64)
    w = weight.astype(mx.float32).reshape(shape)
    s, b = scales.astype(mx.float32), biases.astype(mx.float32)
    approx = mx.dequantize(q, s, b, group_size=64, bits=bits).reshape(shape)
    magnitude = mx.max(mx.abs(w), axis=-1) + (2**bits - 1) * mx.abs(s) + mx.abs(b)
    # For each group, ||x||₂ ||w - estimate||₂ bounds the dot error.
    # A small positive term protects both norms against FP32 underflow.
    residual = mx.sqrt(mx.sum(mx.square(w - approx), axis=-1) + 2**-110)
    # Reserve 2^-14 of the absolute products for FP32 arithmetic, then
    # cover BF16 storage of the bound itself. sqrt(group_size) = 8.
    err = ((residual + magnitude * (8 * 2**-14)) * (1 + 2**-6)).astype(mx.bfloat16)
    if bits == 5:
        packets = q.view(mx.uint8).reshape(weight.shape[0], -1, 5)
        planes = [part.reshape(weight.shape[0], -1) for part in mx.split(packets, [4], axis=-1)]
        q = mx.concatenate(planes, axis=-1).view(mx.uint32)
    mx.eval(q, scales, biases, err)
    return q, scales, biases, err


def _compact_bounds(x, weight, params, order=None):
    tm, bm = 2, 8
    v, h = weight.shape
    bits = params[0].shape[-1] * 32 // h
    screen_x = x if order is None else x.reshape(-1)[order]
    grouped = screen_x.astype(mx.float32).reshape(-1, 64)
    sums = mx.sum(grouped, axis=-1)
    norms = mx.sqrt(mx.sum(mx.square(grouped), axis=-1) + 2**-110)
    groups = (v + tm * bm - 1) // (tm * bm)
    estimate, upper = _kernel(
        "compact_screen_lm_head", ("codes", "scales", "biases", "errors", "x", "sums", "norms"),
        ("estimate", "upper"),
    )(
        inputs=[*params, screen_x, sums, norms],
        template=[("H", h), ("V", v), ("TM", tm), ("BITS", bits)],
        grid=(groups * bm * 32, 1, 1), threadgroup=(bm * 32, 1, 1),
        output_shapes=[(v,), (v,)], output_dtypes=[mx.float32] * 2,
    )
    # Any one exact row supplies a lower bound on the maximum. Recheck
    # the highest estimate in FP32 before selecting the remaining rows.
    row = weight[mx.argmax(estimate, keepdims=True)]
    terms = row.astype(mx.float32) * x.astype(mx.float32).reshape(1, h)
    score = mx.sum(terms, axis=-1)
    # Cover both reduction trees and a full BF16 bin. A strict
    # upper > threshold must keep all possible ties, including at 0.
    threshold = (score - mx.sum(mx.abs(terms), axis=-1) * 2**-14
                 - mx.abs(score) * 2**-7 - 2**-50)
    return upper, threshold


def _candidates(x, weight, params, order):
    # An out-of-range row screens as all zeros, retaining every ID.
    # The exact pass always sees the untouched input.
    safe = mx.where(mx.all(mx.abs(x) <= 2.0**32), x, mx.zeros_like(x))
    upper, threshold = _compact_bounds(safe, weight, params, order)
    v = weight.shape[0]
    # Capacity equals the vocabulary. No host readback or overflow
    # fallback is needed even when all logits round to the same value.
    count, ids = _kernel("q8_screen_select", ("upper", "thr"), ("count", "cand"), atomic=True)(
        inputs=[upper, threshold], template=[("R", 1), ("V", v), ("CAP", v)],
        grid=(v, 1, 1), threadgroup=(256, 1, 1), init_value=0,
        output_shapes=[(1,), (v,)], output_dtypes=[mx.uint32, mx.uint32],
    )
    return count, ids, threshold


@mx.compile
def _screen(x, weight, params, order, values, bias):
    count, ids, threshold = _candidates(x, weight, params, order)
    v, h = weight.shape
    logits, = _kernel(
        "gather_gemv", ("mat", "vec", "cand", "count"), ("out",), "multirow_gemv.h",
    )(
        inputs=[weight, x, ids, count],
        template=[("T", x.dtype), ("R", 1), ("IN", h), ("OUT", v),
                  ("BM", 8), ("BN", 1), ("SM", 1), ("SN", 32), ("TM", 4), ("TN", 4)],
        grid=(((v + 31) // 32) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(v,)], output_dtypes=[x.dtype],
    )
    result, = _kernel(
        "screen_final", ("rech", "cand", "count", "ttab", "bias", "thr"), ("out",),
        "gumbel_splitmix64.h",
    )(
        inputs=[logits, ids, count, values, bias, threshold],
        template=[("CAP", v), ("TG", 256), ("R", 1)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1,)], output_dtypes=[mx.int32],
    )
    return result.astype(mx.uint32).reshape(x.shape[:-1])


class GreedyHead:
    """Prepare a frozen BF16 [vocab, width] matrix for argmax(x @ weight.T).

    Returns only token IDs. Preparation is synchronous and keeps additional
    packed data in memory. Rebuild after updates. Auto uses the full projection
    on unqualified layouts, devices, MLX versions and multi-row inputs.
    Set group_columns to override automatic grouping by column deviation
    in the screening copy. Exact projections always use the original order.
    """

    def __init__(self, weight: mx.array, *, implementation: str = "auto",
                 group_columns: bool | None = None):
        if weight.ndim != 2 or not weight.size or weight.dtype != mx.bfloat16:
            raise ValueError("expected a nonempty BF16 weight matrix [vocab, width]")
        if implementation not in ("auto", "full", "screen"):
            raise ValueError("implementation must be auto, full or screen")
        if group_columns is not None and type(group_columns) is not bool:
            raise ValueError("group_columns must be a boolean or None")
        self._weight = weight[:]
        self._v, self._h = weight.shape
        self.nbytes = 0
        self.bits = None
        self.screened = False
        self.grouped = False
        if implementation == "full" or (implementation == "auto" and weight.shape not in _LAYOUTS):
            return
        if (self._h not in (1024, 2048) or not 4096 <= self._v <= 262144
                or mx.default_device() != mx.gpu or mx.__version__ != "0.32.5"
                or architecture() != "applegpu_g17d"):
            if implementation == "screen":
                raise ValueError("screen needs MLX 0.32.5 on applegpu_g17d, width 1024 or 2048 "
                                 "and a vocabulary of 4096 to 262144")
            return
        if not mx.all(mx.abs(weight) <= 2.0**32).item():
            if implementation == "screen":
                raise ValueError("screen requires finite weights of magnitude at most 2^32")
            return
        # At width 2048 the extra bit limits expensive rechecks on
        # diffuse logits. Only the screening copy is quantized.
        self.bits = 4 if self._h == 1024 else 5
        # On the ASR projection, grouping channels of similar variation
        # tightens the L2 bound for hidden rows with strong outliers.
        self.grouped = weight.shape == (151936, 2048) if group_columns is None else group_columns
        self._order = None
        if self.grouped:
            sample = weight[:16384].astype(mx.float32)
            self._order = mx.argsort(mx.std(sample, axis=0))
            mx.eval(self._order)
            del sample
        blocks = []
        for i in range(0, self._v, 8192):
            block = weight[i:i+8192]
            if self.grouped:
                block = block[:, self._order]
            blocks.append(_pack(block, self.bits))
        self._params = tuple(mx.concatenate(parts) for parts in zip(*blocks))
        self._values = mx.arange(65536, dtype=mx.uint16).view(mx.bfloat16).astype(mx.float32)
        self._bias = mx.zeros((self._v,), dtype=mx.float32)
        extra = (*self._params, self._values, self._bias)
        mx.eval(*extra)
        self.nbytes = sum(a.nbytes for a in extra)
        if self.grouped:
            self.nbytes += self._order.nbytes
        self.screened = True

    def _candidates(self, x):
        return _candidates(x, self._weight, self._params, self._order)

    def __call__(self, x: mx.array) -> mx.array:
        if not x.ndim or not x.size or x.shape[-1] != self._h or x.dtype != mx.bfloat16:
            raise ValueError(f"expected nonempty BF16 input with width {self._h}")
        if not self.screened or x.size != self._h or mx.default_device() != mx.gpu:
            return mx.argmax(x @ self._weight.T, axis=-1)

        return _screen(x, self._weight, self._params, self._order, self._values, self._bias)
