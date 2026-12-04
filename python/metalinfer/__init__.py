"""MetalInfer — High-performance Metal inference kernels for Apple Silicon (MLX backend)."""

from .device import architecture, device_info, device_name, is_qualified
from .ops import (
    accept_len,
    gumbel_noise_f32,
    moe_slot_m4_qmv,
    moe_slot_m4_qmv_swiglu,
    moe_slot_plan_m4,
    multirow_gemv,
    multirow_gemv_qkv3,
    packed_residual_rmsnorm,
    sample_gumbel,
    sample_topkp,
    xattn_verify,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "accept_len",
    "architecture",
    "device_info",
    "device_name",
    "gumbel_noise_f32",
    "is_qualified",
    "moe_slot_m4_qmv",
    "moe_slot_m4_qmv_swiglu",
    "moe_slot_plan_m4",
    "multirow_gemv",
    "multirow_gemv_qkv3",
    "packed_residual_rmsnorm",
    "sample_gumbel",
    "sample_topkp",
    "xattn_verify",
]
