"""MetalInfer PyTorch MPS backend (zero-build Metal shaders via `torch.mps.compile_shader`)."""

from ._lossless import LosslessBF16
from .ops import (
    attn_res,
    causal_depthwise_conv,
    gdn_fused_prep,
    h3_gate_adaln_bf16,
    h3_gate_adaln_quantize_int8,
    h3_qkv_rope_bf16,
    h3_quantize_bf16_int8_rows,
    moe_swiglu_scaled,
    paged_attention_decode,
    paged_kv_write,
    sample_gumbel,
)

__all__ = [
    "LosslessBF16",
    "attn_res",
    "causal_depthwise_conv",
    "gdn_fused_prep",
    "h3_gate_adaln_bf16",
    "h3_gate_adaln_quantize_int8",
    "h3_qkv_rope_bf16",
    "h3_quantize_bf16_int8_rows",
    "moe_swiglu_scaled",
    "paged_attention_decode",
    "paged_kv_write",
    "sample_gumbel",
]
