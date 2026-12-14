"""MetalInfer — High-performance Metal inference kernels for Apple Silicon (MLX & PyTorch MPS)."""
from __future__ import annotations

from ._paths import list_gpu_kernels, read_gpu_source, read_include

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "list_gpu_kernels",
    "read_gpu_source",
    "read_include",
]

try:
    from .device import architecture, device_info, device_name, is_qualified
    from .ops import (
        accept_len,
        attn_res,
        attn_res_mix,
        attn_res_streams,
        causal_depthwise_conv,
        flash_banded_attention,
        gated_residual_layer_norm_modulate_4096,
        gdn_fused_prep,
        gumbel_noise_f32,
        h3_gate_adaln_bf16,
        h3_gate_adaln_quantize_int8,
        h3_qkv_rope_bf16,
        h3_quantize_bf16_int8_rows,
        interleaved_qk_norm_rope,
        l2_clip_fused,
        layer_norm_modulate_4096,
        moe_combine_rows,
        moe_combine_sorted,
        moe_slot_m4_qmv,
        moe_slot_m4_qmv_swiglu,
        moe_slot_plan_m4,
        moe_swiglu_scaled,
        multirow_gemv,
        multirow_gemv_qkv3,
        multirow_gemv_router16,
        packed_residual_rmsnorm,
        paged_attention_decode,
        prefill_gate_out,
        prefill_residual_out,
        prefill_residual_rms,
        rms_norm_fused,
        route_topk,
        sample_gumbel,
        sample_topkp,
        wide_gemv,
        xattn_verify,
    )

    __all__ += [
        "accept_len",
        "architecture",
        "attn_res",
        "attn_res_mix",
        "attn_res_streams",
        "causal_depthwise_conv",
        "flash_banded_attention",
        "device_info",
        "device_name",
        "gated_residual_layer_norm_modulate_4096",
        "gdn_fused_prep",
        "gumbel_noise_f32",
        "h3_gate_adaln_bf16",
        "h3_gate_adaln_quantize_int8",
        "h3_qkv_rope_bf16",
        "h3_quantize_bf16_int8_rows",
        "interleaved_qk_norm_rope",
        "is_qualified",
        "l2_clip_fused",
        "layer_norm_modulate_4096",
        "moe_combine_rows",
        "moe_combine_sorted",
        "moe_slot_m4_qmv",
        "moe_slot_m4_qmv_swiglu",
        "moe_slot_plan_m4",
        "moe_swiglu_scaled",
        "multirow_gemv",
        "multirow_gemv_qkv3",
        "multirow_gemv_router16",
        "packed_residual_rmsnorm",
        "paged_attention_decode",
        "prefill_gate_out",
        "prefill_residual_out",
        "prefill_residual_rms",
        "rms_norm_fused",
        "route_topk",
        "sample_gumbel",
        "sample_topkp",
        "wide_gemv",
        "xattn_verify",
    ]
except ImportError:
    pass
