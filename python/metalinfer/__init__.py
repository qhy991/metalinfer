"""MetalInfer — High-performance Metal inference kernels for Apple Silicon (MLX & PyTorch MPS)."""
from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

from .device import architecture, device_info, device_name, is_qualified
from ._paths import list_gpu_kernels, read_ane_source, read_gpu_source, read_include

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "architecture",
    "device_info",
    "device_name",
    "is_qualified",
    "list_gpu_kernels",
    "read_ane_source",
    "read_gpu_source",
    "read_include",
]

if TYPE_CHECKING:
    from .ops import (
        GreedyHead,
        LosslessBF16,
        accept_len,
        attn_res,
        attn_res_mix,
        attn_res_streams,
        causal_depthwise_conv,
        flash_banded_attention,
        gated_residual_layer_norm_modulate_4096,
        gated_delta_prefill,
        gdn_input_gemv,
        gdn_decode_step,
        gdn_output,
        gdn_prefill_inputs,
        gdn_fused_prep,
        gumbel_noise_f32,
        h3_gate_adaln_bf16,
        h3_gate_adaln_quantize_int8,
        h3_qkv_rope_bf16,
        h3_quantize_bf16_int8_rows,
        hyper_add_read,
        hyper_read,
        interleaved_qk_norm_rope,
        l2_clip_fused,
        layer_norm_modulate_4096,
        moe_combine_rows,
        moe_combine_shared,
        moe_combine_sorted,
        bf16_swiglu_down,
        block_fp8_swiglu_down,
        moe_m4_swiglu_down,
        moe_router_softmax_topk,
        moe_router_sigmoid_topk,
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
        qsa_block_mask,
        qsa_decode_scores,
        qsa_gated_attention,
        qsa_indexer_scores,
        qsa_prep_qk,
        rms_norm_fused,
        route_topk,
        sample_gumbel,
        sample_topkp,
        sample_topkp_gpu,
        split_qk_norm_rope,
        project_qk_norm_rope,
        mpp_swiglu_gemm,
        swiglu_gemv,
        wide_gemv,
        xattn_verify,
    )

_MLX_OPS = (
    "GreedyHead",
    "LosslessBF16",
    "accept_len",
    "attn_res",
    "attn_res_mix",
    "attn_res_streams",
    "causal_depthwise_conv",
    "flash_banded_attention",
    "gated_residual_layer_norm_modulate_4096",
    "gated_delta_prefill",
    "gdn_input_gemv",
    "gdn_decode_step",
    "gdn_output",
    "gdn_prefill_inputs",
    "gdn_fused_prep",
    "gumbel_noise_f32",
    "h3_gate_adaln_bf16",
    "h3_gate_adaln_quantize_int8",
    "h3_qkv_rope_bf16",
    "h3_quantize_bf16_int8_rows",
    "hyper_add_read",
    "hyper_read",
    "interleaved_qk_norm_rope",
    "l2_clip_fused",
    "layer_norm_modulate_4096",
    "moe_combine_rows",
    "moe_combine_shared",
    "moe_combine_sorted",
    "bf16_swiglu_down",
    "block_fp8_swiglu_down",
    "moe_m4_swiglu_down",
    "moe_router_softmax_topk",
    "moe_router_sigmoid_topk",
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
    "qsa_block_mask",
    "qsa_decode_scores",
    "qsa_gated_attention",
    "qsa_indexer_scores",
    "qsa_prep_qk",
    "rms_norm_fused",
    "route_topk",
    "sample_gumbel",
    "sample_topkp",
    "sample_topkp_gpu",
    "split_qk_norm_rope",
    "project_qk_norm_rope",
    "mpp_swiglu_gemm",
    "swiglu_gemv",
    "wide_gemv",
    "xattn_verify",
)

if find_spec("mlx") is not None:
    __all__.extend(_MLX_OPS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str):
    if name not in _MLX_OPS and name != "ops":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    try:
        ops = import_module(".ops", __name__)
    except ModuleNotFoundError as exc:
        if exc.name != "mlx":
            raise
        raise AttributeError(
            f"metalinfer.{name} requires MLX. Install the 'metalinfer[mlx]' extra."
        ) from exc
    value = ops if name == "ops" else getattr(ops, name)
    globals()[name] = value
    return value
