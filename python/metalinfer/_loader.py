"""MSL kernel compiler cache for the MetalInfer Python MLX backend."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from ._contracts import Dispatch
from ._paths import list_gpu_kernels, read_gpu_source, read_include


@lru_cache(maxsize=None)
def compile_kernel(
    name: str,
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    source: str,
    header: str = "",
    ensure_row_contiguous: bool = True,
    atomic_outputs: bool = False,
):
    return mx.fast.metal_kernel(
        name=name,
        input_names=list(input_names),
        output_names=list(output_names),
        source=source,
        header=header,
        ensure_row_contiguous=ensure_row_contiguous,
        atomic_outputs=atomic_outputs,
    )


def dispatch(spec: Dispatch, **inputs):
    kernel = compile_kernel(
        "metalinfer_" + spec.name, spec.inputs, tuple(o.name for o in spec.outputs),
        read_gpu_source(spec.body), header=spec.header, ensure_row_contiguous=spec.row_contiguous,
    )
    return kernel(
        inputs=[inputs[name] for name in spec.inputs], template=list(spec.templates),
        grid=spec.grid, threadgroup=spec.threadgroup,
        output_shapes=[o.shape for o in spec.outputs], output_dtypes=[o.dtype for o in spec.outputs],
    )


__all__ = ["compile_kernel", "dispatch", "list_gpu_kernels", "read_gpu_source", "read_include"]
