"""MSL kernel compiler cache for the MetalInfer Python MLX backend."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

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


__all__ = ["compile_kernel", "list_gpu_kernels", "read_gpu_source", "read_include"]
