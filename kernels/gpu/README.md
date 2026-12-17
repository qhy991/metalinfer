# GPU lane kernels

MSL sources for the GPU lane. Each file is a kernel body only. The host
library in `crates/metalinfer` builds the full `[[kernel]]` wrapper: it
adds the parameter list, the `metal_stdlib` preamble, and any
`<name>_shape`/`<name>_strides`/`<name>_ndim` parameters the body references.

Sources came from three engines. Their notices are in the root `NOTICE`.

| File | From | Contract |
| --- | --- | --- |
| `mpp_bf16_gemm_nt.metal` | apxinf | BF16 `[1,M,K]` x `[N,K]`, M/N/K multiple of 64, Metal 4 MPP |
| `mpp_swiglu_gemm.metal` | MetalInfer, EngineTailor, MLX | Metal 4 BF16 dual projection with the SwiGLU epilogue on cooperative tensors |
| `swiglu_gemv.metal` | MetalInfer, MLX | BF16 gate/up projections with a shared input and fused SiLU product |
| `lossless_bf16_gemv.metal` | MetalInfer | Losslessly packed BF16 projection with optional SwiGLU, plain storage for wide exponent ranges |
| `lossless_bf16_pack.metal` | MetalInfer | SIMD encoding of 128-weight BF16 groups with explicit markers for uncompressed values |
| `lossless_bf16_pack_pair.metal` | MetalInfer | Encode interleaved BF16 gate and up rows directly from two matrices |
| `lossless_bf16_compact.metal` | MetalInfer | Scatter raw BF16 groups by inclusive rank and finalize their descriptors |
| `gated_delta_prefill.metal` | MetalInfer, MLX-LM | BF16 unmasked prefill, packed reduction order and FP32 state |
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
| `moe_slot_m4_qmv.metal` | apxinf (#270) | M=4 FP4/FP8 MoE QMV using the shared `moe_slot_m4.h` tile and `moe_slot_m4_lut.h` |
| `moe_slot_m4_qmv_swiglu.metal` | apxinf (#270) | Fused M=4 shared-weight gate+up MoE QMV with exact capped SwiGLU |
| `multirow_gemv_bf16.metal` | apxinf (#270) | Decode-bit-exact multi-row BF16 GEMV for `M=1..16` |
| `multirow_gemv_qkv3.metal` | apxinf (#270) | 3-way routed sliding-attention `in_proj` GEMV (`C0`, `C1`, `C2`) |
| `q8_screen_lm_head.metal` | apxinf (#270) | Certified Q8 g64 LM-head upper/lower bound screen (`TM=1` for `R > 4`) |
| `compact_screen_lm_head.metal` | MetalInfer | Single-row grouped affine estimates and Cauchy–Schwarz upper bounds for BF16 greedy projection |
| `q8_screen_select.metal` | apxinf (#270) | Atomic sparse candidate compaction for LM-head screen (`atomic_outputs`, `init_value=0`) |
| `xattn_pass1_rows.metal` | apxinf (#270) | Split-KV multi-row banded / sliding-window verify attention pass 1 (`R=1..16`, sinks) |
| `xattn_pass2.metal` | apxinf (#270) | Split-KV verify attention log-sum-exp reduction pass 2 |
| `sample_gumbel_p1.metal` | apxinf (#271) | Chunked deterministic SplitMix64 Gumbel-Max argmax pass 1 |
| `argmax_p2.metal` | apxinf (#271) | Deterministic first-index argmax pass 2 |
| `sample_topkp_stats.metal` | apxinf (#271) | Per-row max logit and softmax normalizer for sparse nucleus compaction |
| `sample_topk_blocks.metal` | this repo | Stable block top-k compaction via FP32 radix selection, optional SIMD partial masses from `topk_mass.h` |
| `sample_nucleus_sums.metal` | MetalInfer | Sum 32 ordered FP32 weights in a SIMD group |
| `sample_nucleus_prefix.metal` | MetalInfer | Exclusive mass preserving the reference order across SIMD groups |
| `sample_radix_bins.metal` | MetalInfer | Stable per-block ranks for one byte of a BF16, FP16 or FP32 score |
| `sample_radix_offsets.metal` | MetalInfer | Prefix counts across blocks for each digit |
| `sample_radix_scatter.metal` | MetalInfer | Scatter token IDs in stable descending score order |
| `sample_topkp_select.metal` | this repo | GPU nucleus prefix and seeded Gumbel-Max over sorted IDs or a block merge with optional parallel mass and near-cutoff refinement |
| `sample_topkp_collect.metal` | apxinf (#271) | Atomic GPU sparse nucleus compaction (`v >= max - 14*T`, `atomic_outputs`, `init_value=0`) |
| `markov_sample_p1.metal` | apxinf (#271) | Fused Markov draft logit + softcap + bias + Gumbel-Max + normalizer pass 1 |
| `markov_sample_p2.metal` | apxinf (#271) | Fused Markov draft Gumbel-Max token + exact probability pass 2 |
| `accept_len.metal` | apxinf (#271) | GPU-side speculative acceptance prefix counter |
| `wide_gemv.metal` | apxinf (#271) | Exact wide GEMV for looped-pass `in_proj`, one SIMD group per row |
| `moe_combine_sorted.metal` | apxinf (#271) | Sorted MoE combine through `inv`, optional `s2`, no-FMA |
| `moe_combine_rows.metal` | apxinf (#271) | Unsorted MoE combine with optional NVFP4 `gs`/`c` gather, no-FMA |
| `screen_lstar.metal` | apxinf (#271) | Q8 screen L* threshold from per-threadgroup `tgmax` |
| `gather_gemv.metal` | apxinf (#271) | Candidate-gather GEMV over `cand[0..count)` for the screen |
| `screen_final.metal` | apxinf (#271) | Screen final exact argmax with `ARGMAX_BETTER` tie-break |
| `prefill_residual_rms.metal` | apxinf (#271) | Prefill residual add + RMSNorm, two F32 outputs |
| `prefill_residual_out.metal` | apxinf (#271) | Prefill `(residual + f32(m)).astype(out_dtype)`, no-FMA |
| `markov_argmax_p1.metal` | apxinf (#271) | Markov argmax pass 1: draft logit + softcap + VB + per-chunk Gumbel-Max |
| `markov_argmax_p2.metal` | apxinf (#271) | Markov argmax pass 2: exact per-chunk winner and probability |
| `loopmix_gemv_t.metal` | apxinf (#271) | Loopmix GEMV_T over `[B, K, N]` BF16, FP32 accumulate, float out |
| `loopmix_down.metal` | apxinf (#271) | Loopmix fused down pair with threadgroup partner exchange |
| `loopmix_down_perm.metal` | apxinf (#271) | Loopmix down pair over pre-permuted uint4 weight, U=6 SGS=2 |
| `loopmix_gates.metal` | apxinf (#271) | Loopmix gain/forget gates mix, strided `x`/`msg` |
| `conv_window.metal` | apxinf (#271) | Concatenate three F32 state rows and `x` into `[1, 3+L, C]`, strided |
| `prefill_static_conv.metal` | apxinf (#271) | Static-K prefill causal conv, returns `(out, nstate)`, strided, no-FMA |
| `gather_qmv_tile.metal` | apxinf (#271) | NVFP4/MXFP8 tile-major QMV with expert gather, U8 scales |
| `prefill_moe_swiglu_v4.metal` | apxinf (#271) | Prefill MoE softcapped SwiGLU v4, optional NVFP4 post-scale, no-FMA |
| `moe_swiglu_scaled.metal` | apxinf (#271) | Scaled MoE SwiGLU, one thread per output element, no-FMA |
| `multirow_gemv_router16.metal` | apxinf (#271) | F32 router GEMV over exact BF16 weight copy, `TM=1` |
| `gather_qmv_tile_swiglu.metal` | apxinf (#271) | Gather QMV tile with fused softcapped SwiGLU, U8 scales |
| `f16_gate_swiglu.metal` | apxinf | Steel FP16 gate GEMM with SwiGLU epilogue; body of `steel_gate_swiglu.h` |
| `f16_gemm_bf16.metal` | apxinf | FP16 GEMM, FP32 accumulate, BF16 output rows `< T`, unpipelined K |
| `f16_gemm_bf16_high.metal` | apxinf | High-half GEMM plus low-half output copy, columns `[NW, N)` |
| `f16_gemm_bf16_steel.metal` | apxinf | Steel unpipelined K-loop FP16 GEMM with `simdgroup_mma.h` |
| `f16_gemm_bf16_wn2.metal` | apxinf | MLX class-g FP16 NN tile (`bm64 bn64 bk16 wm1 wn2`), `WS`/`OFF` |
| `f16_gemm_bf16_wn2_copy_low.metal` | apxinf | 64-thread prologue copying the low half into `[0, NW)` |
| `pad_rows_f16.metal` | apxinf | Cast `T` rows to FP16 and zero the padded rows |
| `q4_row_decode_f16.metal` | apxinf | Affine Q4 row decode, FP16 scales and biases, 8 weights per thread |
| `q4_transpose_decode_bf16.metal` | apxinf | Affine Q4 group-64 transpose decode, BF16 arithmetic |
| `q4_transpose_decode_f16.metal` | apxinf | Affine Q4 group-64 transpose decode, FP16 arithmetic |
| `split_qk_norm_rope.metal` | MetalInfer | BF16 Q/K RMSNorm, half-split partial RoPE and head-major output for GQA |
| `mpp_project_qk_norm_rope.metal` | MetalInfer, EngineTailor | Metal 4 BF16 Q/K projections with per-head RMSNorm and full half-split RoPE |
| `interleaved_qk_norm_rope.metal` | apxinf, mflux | Q/K RMSNorm + interleaved-pair RoPE + head-major layout |
| `swiglu_down_m1_packed.metal` | apxinf | One row, row4-packed down `[256, 3072, 4]` times activation |
| `swiglu_gate_up_m2.metal` | apxinf | Two rows, fused gate/up `[3072, 1024]` with `QwenTTSActivateMultiply` |
| `mpp_f16_gemm_bf16.metal` | apxinf | Metal 4 MPP FP16 GEMM over BF16 output rows `< T`, 64³ tiles |
| `mpp_f16_gemm_bf16_copy_low.metal` | apxinf | 128-thread high-half prologue copying low output into `[0, NW)` |
| `rmsnorm_bf16.metal` | this repo | Baseline arm, BF16 RMSNorm with weight, 256 threads, bit-exact vs `packed_residual_rmsnorm` |
| `add_bf16.metal` | this repo | Baseline arm, elementwise BF16 add |
| `conv_fused.metal` | apxinf (#271) | Fused causal conv + epilogue, modes `None`/`ResidualStart`/`ResidualOut`, static or dynamic K |
| `prefill_dynamic_conv.metal` | apxinf (#271) | Dynamic-K prefill causal conv, strided, no-FMA |
| `prefill_mix_head.metal` | apxinf (#271) | Prefill mix head, BF16 output |
| `prefill_mix_head_opt.metal` | apxinf (#271) | Optimized mix head, optional `DEDUP_X` |
| `prefill_mix_tail.metal` | apxinf (#271) | Prefill mix tail with head mixing, no-FMA |
| `prefill_mix_tail_rms.metal` | apxinf (#271) | Mix tail with fused RMSNorm, optional multi-weight |
| `prefill_gate_out.metal` | apxinf (#271) | Prefill gate output epilogue, no-FMA |
| `l2_clip_fused.metal` | apxinf (#271) | Fused L2-norm clip attention epilogue, `HAS_TAU` |
| `rms_fused.metal` | apxinf (#271) | Fused RMSNorm attention epilogue, optional weight |
| `xattn_xr_probe.metal` | apxinf (#271) | Cross-attention XR probe |
| `xattn_pass2_gate.metal` | apxinf (#271) | Verify attention pass 2 with sigmoid-gate store |
| `attn_res.metal` | apxinf (#271) | Attention-residual mix, two-phase softmax over blocks, `REGS` variant |
| `h3_gate_adaln_bf16_exact_simd.metal` | h3-metal (MiniMax-H3) | Fused BF16 residual gate + exact 256-way SIMD-shuffle RMSNorm + AdaLN modulation |
| `h3_qkv_rope_bf16_simd.metal` | MetalInfer / h3-metal | Register QKV split, MLX BF16 weighted RMSNorm and full or partial split-half RoPE |
| `h3_qkv_rope_bf16_coop.metal` | h3-metal (MiniMax-H3) | Cooperative BF16 QKV split + per-head Q/K RMSNorm + split-half RoPE (4 heads/TG, D=128) |
| `gated_residual_layer_norm_modulate_4096.metal` | EngineTailor (Qwen-Image 2.1) | Fused tanh-gated residual + LayerNorm-4096 + AdaLN scale modulation (BF16) |
| `h3_gate_adaln_quantize_int8.metal` | h3-metal (MiniMax-H3) | Fused BF16 residual gate + SIMD RMSNorm + AdaLN + dynamic per-row symmetric INT8 quantizer |
| `h3_quantize_bf16_int8_rows.metal` | h3-metal (MiniMax-H3) | Dynamic per-row symmetric BF16 → INT8 quantizer with SIMD max-abs reduction |
| `paged_kv_write.metal` | this repo | True in-place PagedAttention KV-cache scatter (`slot_mapping` -> physical pages; Rust Native & PyTorch MPS) |
| `paged_attention_decode.metal` | this repo | 8-SIMD-group online-softmax GQA PagedAttention decode, optional split KV (Rust Native, PyTorch MPS & MLX) |
| `paged_attention_reduce.metal` | this repo | FP32 online softmax merge for split paged attention |
| `hyper_norm.metal` | hybrid-moe (Qwen4), MetalInfer | Grouped four-stream RMSNorm with FP32 scale, optionally fusing BF16 gated residual injection |
| `hyper_down_act.metal` | hybrid-moe (Qwen4) | Fused GEMV with separate down and injection matrices + contract-off BF16 `silu(v/C)` and `2*sigmoid(v/C)` epilogue |
| `hyper_up_mix.metal` | hybrid-moe (Qwen4) | Fused Hyper-Connection up-projection + `sigmoid(up) * normed` sequential 4-stream mean |
| `hyper_up_mix_mpp.metal` | MetalInfer, EngineTailor, MLX | Metal 4 tiled BF16 up projection, sigmoid and four-stream mean for prefill |
| `moe_router_softmax_topk.metal` | hybrid-moe (Qwen4) | Stable descending top-k IDs and selected FP32 softmax with BF16 output |
| `moe_router_sigmoid_topk.metal` | MetalInfer | Stable top-k using corrected sigmoid scores, normalized FP32 weights without the correction |
| `moe_combine_shared.metal` | MetalInfer | FP32 top-8 or top-16 weighted sum, BF16 shared expert with optional sigmoid gate |
| `moe_affine_q4_swiglu.metal` | MetalInfer / MLX | Group-64 affine Q4 interleaved projections and capped SwiGLU on M=4 routes |
| `moe_affine_q4_down.metal` | MetalInfer / MLX | Group-64 affine Q4 down projection on the same route |
| `bf16_moe_swiglu.metal` | MetalInfer (MiniCPM5) | Separate BF16 gate and up expert matrices, direct or grouped SwiGLU |
| `bf16_moe_down.metal` | MetalInfer (MiniCPM5) | BF16 down projection preserving original pair order |
| `block_fp8_swiglu.metal` | MetalInfer (Qwen4) | Routed E4M3 gate and up projections with FP32 scales per 128 × 128 tile, BF16 SwiGLU |
| `block_fp8_down.metal` | MetalInfer (Qwen4) | Routed E4M3 down projection with BF16 rounding and original pair order |
| `mxfp8_gather_gate_up_swiglu.metal` | hybrid-moe (Qwen4) | Fused MXFP8 (group-32 shared exponent) gathered `gate+up` GEMV with SwiGLU activation epilogue |
| `mxfp8_down_shared_combine.metal` | hybrid-moe (Qwen4) | Fused MXFP8 routed-expert down-projection + weighted combine with gated shared expert |
| `gdn_input_gemv.metal` | MetalInfer, apxinf GEMV helper | Four GDN decode projections with separate BF16 matrices and split-K scalar gates |
| `gdn_output.metal` | MetalInfer, MLX-LM | Fused 128-wide RMSNorm and FP32 SiLU or sigmoid gate for BF16 GDN prefill |
| `gdn_prefill_inputs.metal` | MetalInfer, MLX-LM | Four-tap BF16 convolution, history, SiLU, BF16 or FP32 normalized Q/K and scalar gates |
| `gdn_decode_step.metal` | hybrid-moe (Qwen4), MetalInfer, MLX-LM | Single-launch Gated-Delta-Net decode step (conv1d state update, Q/K norm, FP32 recurrence, gated RMSNorm) |
| `gated_delta_pipelined_16.metal` | hybrid-moe (Qwen4) | 16-lane pipelined Gated-Delta-Net prefill recurrence kernel |
| `qsa_indexer_scores.metal` | hybrid-moe (Qwen4) | Tail-safe BF16 four-head causal scores with FP32 accumulation |
| `qsa_indexer_scores_mpp.metal` | hybrid-moe (Qwen4) | Metal 4 four-head causal scores, full tiles with early masking |
| `qsa_prep_qk.metal` | hybrid-moe (Qwen4) | QSA interleaved query and gate, RMSNorm, 64-channel position rotation and head-major Q/K |
| `qsa_decode_index_score.metal` | hybrid-moe (Qwen4) | QSA single-token four-head normalization, partial RoPE and compressed-key scoring |
| `qsa_decode_select_mask.metal` | hybrid-moe (Qwen4) | Stable per-row radix top-k over FP32 block scores, expanded directly into a four-token Boolean mask |
| `qsa_dense_sdpa_pass1.metal` | hybrid-moe (Qwen4) | QSA Pass-1 dense split-K SDPA partial accumulator |
| `qsa_masked_sdpa_pass1.metal` | hybrid-moe (Qwen4) | QSA Pass-1 block-masked split-K SDPA partial accumulator |
| `qsa_sdpa_pass2_gate.metal` | hybrid-moe (Qwen4) | QSA Pass-2 split-K merge with exact `sigmoid(gate) * output` epilogue |
| `lmhead_screen_gather.metal` | hybrid-moe (Qwen4) | Exact BF16 survivor gather/recheck stage for certified Q8 `lm_head` argmax screen |

## NAX full attention

`nax_full_attention` is header-only. There is no `nax_full_attention.metal`.
The kernel body is the `inkling2_nax` namespace (`kernels/include/nax_kernel.h`)
plus the `NAX_BODY` call site (`kernels/include/nax_kernel_body.h`). The
banded-attention template comes from MLX 0.32.4 `steel/attn/nax.h` and
`steel/utils.h`, inlined into `kernels/include/steel_attn_nax.h`.

## Multi-row GEMV

Include `kernels/include/multirow_gemv.h` for the BF16, routed QKV, router16
and two candidate-gather entry points. They share the same FP32 reduction
order. Split-K groups synchronize all lanes before reading other groups'
partials. Select TM = 1 when a QKV boundary falls inside a four-row tile.

## Shape driven geometry

Two kernels take their dispatch size from the input shapes instead of a fixed
grid. The host computes the grid.

`causal_depthwise_conv` uses `grid = [C, L, 1]` and
`threadgroup = [1024 / time, time, 1]` where `time` is the largest power of
two at most 32 that does not exceed `L`.

`flash_source` uses `grid = [((L + 31) / 32) * 128, HQ, B]` and
`threadgroup = [128, 1, 1]`. Its `dims` input is `[L, S, left_padding...]`.

`conv_fused` uses `grid = [C, L, 1]` and `threadgroup = [min(C, 256), 1, 1]`.
Its `mode` template selects the epilogue: `0` outputs `T` directly, `1`
outputs F32 residual start, `2` adds residual and casts to output dtype.

## MPP headers

The `mpp_*.metal` files include `<metal_tensor>` and
`MetalPerformancePrimitives`. They compile only against the Metal 4 SDK and
run only on hardware with MPP support. Their shared header lives in
`kernels/include/metal_tensor_mpp.h`.
