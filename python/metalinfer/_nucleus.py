"""Stable sorting for unbounded top-p sampling."""
from functools import lru_cache

import mlx.core as mx

from ._loader import compile_kernel, read_gpu_source, read_include


@lru_cache(maxsize=1)
def _radix_kernels():
    header = read_include("sample_radix.h")
    bins = compile_kernel(
        "metalinfer_sample_radix_bins", ("x", "order"), ("histogram", "ranks"),
        read_gpu_source("sample_radix_bins.metal"), header=header,
    )
    offsets = compile_kernel(
        "metalinfer_sample_radix_offsets", ("histogram",), ("offsets", "totals"),
        read_gpu_source("sample_radix_offsets.metal"), header=header,
    )
    scatter = compile_kernel(
        "metalinfer_sample_radix_scatter", ("order", "ranks", "offsets", "totals"), ("ids",),
        read_gpu_source("sample_radix_scatter.metal"), header=header,
    )
    return bins, offsets, scatter


def _radix_order(x):
    """Descending finite logits, stable by token ID. Invalid scores last."""
    if x.dtype not in (mx.bfloat16, mx.float16, mx.float32) or x.ndim != 2:
        raise ValueError("radix requires BF16, FP16 or FP32 rows")
    rows, vocab = x.shape
    if not rows or not 1 <= vocab <= 262144:
        raise ValueError("radix requires nonempty rows with vocabulary <= 262144")
    bins, offsets, scatter = _radix_kernels()
    blocks = (vocab + 255) // 256
    group = (256, 1, 1)
    grid = (blocks * 256, rows, 1)
    hist_shape = (rows, 256, blocks)
    order = mx.zeros((1,), mx.uint32)
    for digit in range(x.itemsize):
        template = [("N", vocab), ("BLOCKS", blocks), ("PASS", digit)]
        hist, ranks = bins(
            inputs=[x, order], template=template, grid=grid, threadgroup=group,
            output_shapes=[hist_shape, x.shape], output_dtypes=[mx.uint32, mx.uint32],
        )
        preceding, totals = offsets(
            inputs=[hist], template=[("BLOCKS", blocks)],
            grid=(256 * 256, rows, 1), threadgroup=group,
            output_shapes=[hist_shape, (rows, 256)], output_dtypes=[mx.uint32, mx.uint32],
        )
        order, = scatter(
            inputs=[order, ranks, preceding, totals], template=template, grid=grid, threadgroup=group,
            output_shapes=[x.shape], output_dtypes=[mx.uint32],
        )
    return order


@lru_cache(maxsize=1)
def _nucleus_kernels():
    header = read_include("sample_nucleus.h")
    sums = compile_kernel(
        "metalinfer_sample_nucleus_sums", ("x", "order", "params_f"), ("sums",),
        read_gpu_source("sample_nucleus_sums.metal"), header=header,
    )
    prefix = compile_kernel(
        "metalinfer_sample_nucleus_prefix", ("sums",), ("prefix",),
        read_gpu_source("sample_nucleus_prefix.metal"),
    )
    gumbel = read_include("gumbel_splitmix64.h")
    p1 = compile_kernel(
        "metalinfer_sample_nucleus_p1", ("x", "meta_u", "inv_t", "order", "stats", "prefix"),
        ("pv", "pi"), read_gpu_source("sample_gumbel_p1.metal"), header=gumbel + "\n" + header,
    )
    p2 = compile_kernel(
        "metalinfer_argmax_p2", ("pv", "pi"), ("out",),
        read_gpu_source("argmax_p2.metal"), header=gumbel,
    )
    return sums, prefix, p1, p2


def _sample_nucleus(x, order, stats, params, meta):
    """Sample sorted rows in parallel while preserving the FP32 scan order."""
    rows, vocab = x.shape
    groups = (vocab + 31) // 32
    chunks = (vocab + 2047) // 2048
    sums, prefix, p1, p2 = _nucleus_kernels()
    totals, = sums(
        inputs=[x, order, params], template=[("N", vocab)],
        grid=((vocab + 255) // 256 * 256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, groups)], output_dtypes=[mx.float32],
    )
    mass, = prefix(
        inputs=[totals], template=[("GROUPS", groups)],
        grid=(32, rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, groups)], output_dtypes=[mx.float32],
    )
    pv, pi = p1(
        inputs=[x, meta, params, order, stats, mass],
        template=[("N", vocab), ("NC", chunks), ("CH", 2048), ("TG", 256)],
        grid=(chunks * 256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, chunks)] * 2, output_dtypes=[mx.float32, mx.uint32],
    )
    return p2(
        inputs=[pv, pi], template=[("NC", chunks), ("TG", 256)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.uint32],
    )[0].astype(mx.int32)
