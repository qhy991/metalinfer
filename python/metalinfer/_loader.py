"""MSL source loader and kernel cache for the MetalInfer Python MLX backend.

Reads `.metal` kernel bodies and `.h` headers from a single source of truth:
1. Packaged `metalinfer/_kernels/{gpu,include}` inside an installed wheel;
2. Repository root `kernels/{gpu,include}` when running from a source checkout.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import mlx.core as mx


def _kernels_root() -> Path:
    here = Path(__file__).resolve().parent
    packaged = here / "_kernels"
    if (packaged / "gpu").is_dir():
        return packaged
    # Editable / source checkout: <repo>/python/metalinfer/_loader.py
    repo_kernels = here.parents[1] / "kernels"
    if (repo_kernels / "gpu").is_dir():
        return repo_kernels
    raise FileNotFoundError(
        f"MetalInfer kernel directory not found at {packaged} or {repo_kernels}"
    )


@lru_cache(maxsize=None)
def read_gpu_source(filename: str) -> str:
    return (_kernels_root() / "gpu" / filename).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def read_include(filename: str) -> str:
    return (_kernels_root() / "include" / filename).read_text(encoding="utf-8")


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


def list_gpu_kernels() -> Sequence[str]:
    gpu_dir = _kernels_root() / "gpu"
    return sorted(p.stem for p in gpu_dir.glob("*.metal"))
