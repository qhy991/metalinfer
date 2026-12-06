"""Zero-build PyTorch MPS Metal shader wrapper generator & compiler cache.

Reads the exact same body-only `.metal` files from `kernels/gpu/` (single source
of truth shared with MLX and Rust native Metal), wraps them with a complete
`[[kernel]]` signature supporting:
- read-only `const device T*` inputs
- freshly allocated `device T*` outputs
- true zero-copy in-place mutable `device T*` (`inout`) bindings (e.g. PagedAttention KV cache)
- compile-time dtype/int/bool template specialization
and compiles them via `torch.mps.compile_shader`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import torch

from .._paths import read_gpu_source, read_include

_DTYPE_TO_MSL: dict[torch.dtype, str] = {
    torch.float32: "float",
    torch.float16: "half",
    torch.bfloat16: "bfloat",
    torch.int32: "int",
    torch.int8: "int8_t",
    torch.uint8: "uint8_t",
    torch.bool: "bool",
}
if hasattr(torch, "uint32"):
    _DTYPE_TO_MSL[torch.uint32] = "uint"


def dtype_to_msl(dtype: torch.dtype) -> str:
    if dtype not in _DTYPE_TO_MSL:
        raise TypeError(f"unsupported PyTorch MPS dtype for MetalInfer: {dtype}")
    return _DTYPE_TO_MSL[dtype]


def _build_msl_source(
    fn_name: str,
    body: str,
    input_specs: tuple[tuple[str, str], ...],
    mutable_specs: tuple[tuple[str, str], ...],
    templates: tuple[tuple[str, str, Any], ...],
    header: str = "",
) -> str:
    """Build a complete MSL translation unit around a MetalInfer body-only `.metal` file."""
    lines = [
        "#include <metal_stdlib>",
        "using namespace metal;",
    ]
    if header:
        lines.append(header)

    for tname, tkind, tval in templates:
        if tkind == "dtype":
            lines.append(f"using {tname} = {tval};")
        elif tkind == "bool":
            lines.append(f"constant constexpr bool {tname} = {'true' if tval else 'false'};")
        elif tkind == "int":
            lines.append(f"constant constexpr int {tname} = {int(tval)};")
        else:
            raise ValueError(f"unknown template kind: {tkind}")

    params: list[str] = []
    buf_idx = 0
    for pname, msl_t in input_specs:
        params.append(f"    device const {msl_t}* {pname} [[buffer({buf_idx})]]")
        buf_idx += 1
    for pname, msl_t in mutable_specs:
        params.append(f"    device {msl_t}* {pname} [[buffer({buf_idx})]]")
        buf_idx += 1

    # Always inject standard Metal grid/threadgroup/SIMD identifiers used by MetalInfer bodies
    params.extend([
        "    uint3 thread_position_in_grid [[thread_position_in_grid]]",
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint3 threads_per_threadgroup [[threads_per_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
    ])

    lines.append(f"kernel void {fn_name}(")
    lines.append(",\n".join(params))
    lines.append(") {")
    lines.append(body)
    lines.append("}")
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=None)
def compile_mps_kernel(
    fn_name: str,
    gpu_filename: str,
    input_specs: tuple[tuple[str, str], ...],
    mutable_specs: tuple[tuple[str, str], ...],
    templates: tuple[tuple[str, str, Any], ...] = (),
    header: str = "",
):
    body = read_gpu_source(gpu_filename)
    src = _build_msl_source(fn_name, body, input_specs, mutable_specs, templates, header=header)
    lib = torch.mps.compile_shader(src)
    return getattr(lib, fn_name)


def ensure_mps_contiguous(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.device.type != "mps":
        raise ValueError(f"tensor `{name}` must be on device 'mps', got {t.device}")
    return t if t.is_contiguous() else t.contiguous()


__all__ = [
    "compile_mps_kernel",
    "dtype_to_msl",
    "ensure_mps_contiguous",
    "read_gpu_source",
    "read_include",
]


@lru_cache(maxsize=256)
def scalar_f32(value: float) -> torch.Tensor:
    """Return a cached 1-element float32 MPS tensor (avoids per-call CPU->MPS H2D sync)."""
    return torch.tensor([float(value)], dtype=torch.float32, device="mps")


@lru_cache(maxsize=256)
def scalar_i32(value: int) -> torch.Tensor:
    """Return a cached 1-element int32 MPS tensor (avoids per-call CPU->MPS H2D sync)."""
    return torch.tensor([int(value)], dtype=torch.int32, device="mps")
