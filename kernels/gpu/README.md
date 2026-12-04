# GPU lane kernels

MSL sources for the GPU lane. Each file is a kernel body only. The host
library in `crates/metal-kernels` builds the full `[[kernel]]` wrapper: it
adds the parameter list, the `metal_stdlib` preamble, and any
`<name>_shape`/`<name>_strides`/`<name>_ndim` parameters the body references.

Sources came from three engines. Their notices are in the root `NOTICE`.

| File | From | Contract |
| --- | --- | --- |
| `mpp_bf16_gemm_nt.metal` | apxinf | BF16 `[1,M,K]` x `[N,K]`, M/N/K multiple of 64, Metal 4 MPP |
| `mpp_f16_gemm_bf16.metal` | apxinf | FP16 output GEMM over BF16 weights, MPP |
| `gated_delta_eight_lanes.metal` | apxinf, MLX-VLM | Gated-DeltaNet recurrence, `Dv` multiple of 32 |
| `gated_delta_four_values.metal` | apxinf, MLX-VLM | Same, `Dv` multiple of 16, slower layout |
| `gdn_fused_prep.metal` | apxinf, Graft | Causal conv + SiLU + q/k/v split + qk norm in one launch |
| `packed_residual_rmsnorm.metal` | apxinf | Residual add + RMSNorm, width 2048, 256 threads |
| `layer_norm_modulate_4096.metal` | apxinf | LayerNorm + modulation, width 4096 |
| `causal_depthwise_conv.metal` | apxinf | BF16 `[1,L,C]` depthwise conv, zero history |
| `qk_norm_rope.metal` | apxinf | BF16 q/k RMSNorm + RoPE |
| `rope_half_split.metal` | apxinf, MLX-VLM | Half-split partial rotary embedding |
| `swiglu_gate_up_m1_packed.metal` | apxinf | M=1 fused gate/up projection + SwiGLU |
| `flash_source.metal` | inkling2 | BF16 banded flash attention with sinks, extracted from `vendor/kernels.py` |
| `router_source.metal` | inkling2 | Fused sigmoid + top-k MoE router, `E` multiple of 32 |
| `moe_slot_plan_m4.metal` | apxinf (#270) | Packs MoE routing pairs sharing an expert into M=4 slots |
| `moe_slot_m4_qmv.metal` | apxinf (#270) | Vectorized M=4 shared-weight FP4/FP8 MoE QMV (LUT + `uint32`/`vec4`) |
| `moe_slot_m4_qmv_swiglu.metal` | apxinf (#270) | Fused M=4 shared-weight gate+up MoE QMV with exact capped SwiGLU |
| `multirow_gemv_bf16.metal` | apxinf (#270) | Decode-bit-exact multi-row BF16 GEMV for `M=1..16` |
| `multirow_gemv_qkv3.metal` | apxinf (#270) | 3-way routed sliding-attention `in_proj` GEMV (`C0`, `C1`, `C2`) |
| `q8_screen_lm_head.metal` | apxinf (#270) | Certified Q8 g64 LM-head upper/lower bound screen (`TM=1` for `R > 4`) |
| `q8_screen_select.metal` | apxinf (#270) | Atomic sparse candidate compaction for LM-head screen (`atomic_outputs`, `init_value=0`) |
| `xattn_pass1_rows.metal` | apxinf (#270) | Split-KV multi-row banded / sliding-window verify attention pass 1 (`R=1..16`, sinks) |
| `xattn_pass2.metal` | apxinf (#270) | Split-KV verify attention log-sum-exp reduction pass 2 |
| `sample_gumbel_p1.metal` | apxinf (#271) | Chunked deterministic SplitMix64 Gumbel-Max argmax pass 1 |
| `argmax_p2.metal` | apxinf (#271) | Deterministic first-index argmax pass 2 |
| `sample_topkp_stats.metal` | apxinf (#271) | Per-row max logit and softmax normalizer for sparse nucleus compaction |
| `sample_topkp_collect.metal` | apxinf (#271) | Atomic GPU sparse nucleus compaction (`v >= max - 14*T`, `atomic_outputs`, `init_value=0`) |
| `markov_sample_p1.metal` | apxinf (#271) | Fused Markov draft logit + softcap + bias + Gumbel-Max + normalizer pass 1 |
| `markov_sample_p2.metal` | apxinf (#271) | Fused Markov draft Gumbel-Max token + exact probability pass 2 |
| `accept_len.metal` | apxinf (#271) | GPU-side speculative acceptance prefix counter |

## Shape driven geometry

Two kernels take their dispatch size from the input shapes instead of a fixed
grid. The host computes the grid.

`causal_depthwise_conv` uses `grid = [C, L, 1]` and
`threadgroup = [1024 / time, time, 1]` where `time` is the largest power of
two at most 32 that does not exceed `L`.

`flash_source` uses `grid = [((L + 31) / 32) * 128, HQ, B]` and
`threadgroup = [128, 1, 1]`. Its `dims` input is `[L, S, left_padding...]`.

## MPP headers

The `mpp_*.metal` files include `<metal_tensor>` and
`MetalPerformancePrimitives`. They compile only against the Metal 4 SDK and
run only on hardware with MPP support. Their shared header lives in
`kernels/include/metal_tensor_mpp.h`.
