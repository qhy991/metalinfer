"""Lossless group packing for frozen BF16 projections."""
from __future__ import annotations

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source, read_include
from ._validation import lossless_geometry


def storage_bounds(elements, *, share_weights=False):
    """Bounds on the packed bytes, excluding retained source matrices."""
    if not elements or elements % 128:
        raise ValueError("expected complete groups of 128 BF16 values")
    groups = elements // 128
    if share_weights:
        return groups * 193, groups * 193
    fixed = groups * (128 + 64 + 4)
    # An empty fallback bank still has one valid binding.
    return fixed + 256, fixed + 256 * groups


def _encode(w, up, share_weights):
    sources = [mx.contiguous(w)]
    if up is not None:
        sources.append(mx.contiguous(up))
    groups = w.size // 128 * len(sources)
    name = "lossless_bf16_pack_pair" if up is not None else "lossless_bf16_pack"
    kernel = compile_kernel(
        "metalinfer_" + name, ("weight", "up")[:len(sources)], ("payload", "exponent", "descriptors"),
        read_gpu_source(name + ".metal"), header=read_include("lossless_bf16.h"),
    )
    low, high, index = kernel(
        inputs=sources, template=[("G", w.shape[1] // 128)] if up is not None else [],
        grid=(groups * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(groups * 32,), (groups * 16,), (groups,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint8 if share_weights else mx.uint32],
    )
    return low, high, index, sources


def _compact(low, high, index, sources, ranks, count):
    if count:
        kernel = compile_kernel(
            "metalinfer_lossless_bf16_compact", ("weight", "up", "bases", "ranks"),
            ("descriptors", "overflow"), read_gpu_source("lossless_bf16_compact.metal"),
            header=read_include("lossless_bf16.h"),
        )
        index, overflow = kernel(
            inputs=[sources[0], sources[-1], index, ranks],
            template=[("G", sources[0].shape[1] // 128), ("SWIGLU", int(len(sources) == 2))],
            grid=(index.size, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[index.shape, (count, 128)], output_dtypes=[mx.uint32, mx.bfloat16],
        )
    else:
        overflow = mx.zeros((1, 128), dtype=mx.bfloat16)
    return low, high, index, overflow


def _batch(pairs, share_weights=False):
    if not pairs:
        return []
    parts = [_encode(w, up, share_weights) for w, up in pairs]
    if share_weights:
        # No prefix scan, host readback or gather. Bind the original
        # matrices so the GEMV can read wide-exponent groups in place.
        buffers = [(lo, hi, desc, src[0], src[-1]) for lo, hi, desc, src in parts]
    else:
        ranks = [mx.cumsum(p[2] == 256, dtype=mx.uint32) for p in parts]
        counts = [r[-1] for r in ranks]
        sizes = [counts[0].item()] if len(counts) == 1 else mx.stack(counts).tolist()
        buffers = [_compact(*p, r, n) for p, r, n in zip(parts, ranks, sizes, strict=True)]
    mx.eval(buffers)
    return buffers


def _batches(pairs):
    # Both phases read the source matrices directly. Limit live ranks and
    # temporary descriptors to 32 MiB per batch, except for larger singletons.
    batch = []
    size = 0
    for w, up in pairs:
        added = w.size // 128 * (2 if up is not None else 1) * 8
        if batch and size + added > 32 * 2**20:
            yield batch
            batch, size = [], 0
        batch.append((w, up))
        size += added
    if batch:
        yield batch


class LosslessBF16:
    """Prepare one frozen BF16 matrix or a pair of SwiGLU matrices.

    Each [N,K] matrix has a width divisible by 128. Pass a BF16 vector
    [...,K] to get [...,N]. For gate and up pairs, the activation rounds
    to BF16 at the same boundaries as swiglu_gemv. Each row runs as a
    separate vector product. Batched MLX GEMM can round differently.

    By default storage is independent of the source. A wide spread of
    exponents can cost more than raw BF16. With share_weights=True, keep
    the frozen matrices as a fallback for those groups. In this mode
    nbytes counts the encoding only. It excludes the original matrices
    and any contiguous source copies needed for strided weights.
    """

    def __init__(self, weight, up=None, *, share_weights: bool = False):
        geometry = lossless_geometry(weight, up, mx.bfloat16)
        self._bind(geometry, up is not None, _batch([(weight, up)], share_weights)[0])

    @classmethod
    def prepare_many(cls, matrices, *, share_weights: bool = False):
        """Pack BF16 matrices or (gate, up) pairs in order, batching GPU work.

        Uses the same layout as the individual constructor. Set share_weights
        when the source matrices will stay resident and unchanged.
        """
        pairs = []
        geometries = []
        for entry in matrices:
            if isinstance(entry, tuple):
                if len(entry) != 2 or entry[1] is None:
                    raise ValueError("expected BF16 matrices or (gate, up) pairs")
                w, up = entry
            else:
                w, up = entry, None
            if not isinstance(w, mx.array) or (up is not None and not isinstance(up, mx.array)):
                raise ValueError("expected BF16 matrices or (gate, up) pairs")
            pairs.append((w, up))
            geometries.append(lossless_geometry(w, up, mx.bfloat16))
        projections = []
        groups = [pairs] if share_weights else _batches(pairs)
        for group in groups:
            for (_, up), buffers in zip(group, _batch(group, share_weights), strict=True):
                obj = cls.__new__(cls)
                obj._bind(geometries[len(projections)], up is not None, buffers)
                projections.append(obj)
        return projections

    def _bind(self, geometry, paired, buffers):
        self.n, self.k, tm, split = geometry
        self.paired = paired
        self._params = buffers
        self.share_weights = buffers[2].dtype == mx.uint8
        self.nbytes = sum(v.nbytes for v in (buffers[:3] if self.share_weights else buffers))
        self._template = [("IN", self.k), ("OUT", self.n), ("TM", tm),
                          ("SWIGLU", int(self.paired)), ("FUSED_SILU", False), ("SPLIT_PAIR", split)]
        self._tiles = (self.n + tm - 1) // tm
        self._group = (64, 1, 1) if split else (32, 4, 1)
        raw = ("weight", "up") if self.share_weights else ("overflow",)
        name = "metalinfer_lossless_bf16_gemv"
        header = read_include("bf16_math.h")
        if self.share_weights:
            name += "_shared"
            header += "\n#define MI_BF16_SOURCE_FALLBACK 1\n"
        self._kernel = compile_kernel(
            name, ("payload", "exponent", "descriptors", *raw, "x"),
            ("y",), read_gpu_source("lossless_bf16_gemv.metal"), header=header,
        )

    def __call__(self, x):
        if not x.ndim or not x.size or x.shape[-1] != self.k or x.dtype != mx.bfloat16:
            raise ValueError("expected BF16 vectors with the packed width")
        return self._kernel(
            inputs=[*self._params, x], template=self._template,
            grid=(self._group[0], self._tiles, x.size // self.k), threadgroup=self._group,
            output_shapes=[(*x.shape[:-1], self.n)], output_dtypes=[x.dtype],
        )[0]
