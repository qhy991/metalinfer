"""Framework-agnostic MSL source reader for MetalInfer (zero MLX/PyTorch dependency)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence


@lru_cache(maxsize=1)
def kernels_root() -> Path:
    here = Path(__file__).resolve().parent
    packaged = here / "_kernels"
    if (packaged / "gpu").is_dir():
        return packaged
    repo_kernels = here.parents[1] / "kernels"
    if (repo_kernels / "gpu").is_dir():
        return repo_kernels
    raise FileNotFoundError(
        f"MetalInfer kernel directory not found at {packaged} or {repo_kernels}"
    )


@lru_cache(maxsize=None)
def read_gpu_source(filename: str) -> str:
    return (kernels_root() / "gpu" / filename).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def read_ane_source(filename: str) -> str:
    return (kernels_root() / "ane" / filename).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def read_include(filename: str) -> str:
    return (kernels_root() / "include" / filename).read_text(encoding="utf-8")


def list_gpu_kernels() -> Sequence[str]:
    gpu_dir = kernels_root() / "gpu"
    return sorted(p.stem for p in gpu_dir.glob("*.metal"))
