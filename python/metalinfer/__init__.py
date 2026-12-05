"""MetalInfer — High-performance Metal inference kernels for Apple Silicon (MLX backend)."""

from .device import architecture, device_info, device_name, is_qualified
from .ops import (
    accept_len,
    attn_res,
    causal_depthwise_conv,
    gdn_fused_prep,
    gumbel_noise_f32,
    interleaved_qk_norm_rope,
    l2_clip_fused,
    moe_slot_m4_qmv,
    moe_slot_m4_qmv_swiglu,
    moe_slot_plan_m4,
    moe_swiglu_scaled,
    multirow_gemv,
    multirow_gemv_qkv3,
    packed_residual_rmsnorm,
    prefill_residual_rms,
    sample_gumbel,
    sample_topkp,
    xattn_verify,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "accept_len",
    "architecture",
    "attn_res",
    "causal_depthwise_conv",
    "device_info",
    "device_name",
    "gdn_fused_prep",
    "gumbel_noise_f32",
    "interleaved_qk_norm_rope",
    "is_qualified",
    "l2_clip_fused",
    "moe_slot_m4_qmv",
    "moe_slot_m4_qmv_swiglu",
    "moe_slot_plan_m4",
    "moe_swiglu_scaled",
    "multirow_gemv",
    "multirow_gemv_qkv3",
    "packed_residual_rmsnorm",
    "prefill_residual_rms",
    "sample_gumbel",
    "sample_topkp",
    "xattn_verify",
]
