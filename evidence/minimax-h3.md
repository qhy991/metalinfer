# MiniMax-H3 kernels (`h3-metal`)

Extracted and qualified Metal kernels plus full shader inventory from the
MiniMax-H3 native lane
(`EngineTailor-internal/enginetailor/models/minimax_h3/vendor/h3c/h3_shaders.metal`,
83 `kernel void` entry points).

For checkpoint-backed comparisons, see [the 56-head FL2VA
measurements](checkpoints.md#minimax-h3-dit-projections-and-modulation)
and [reproduction steps](../doc/local-models.md#measure-minimax-h3-on-local-dit-weights).
The optional SIMD path rounds to BF16 on both sides of the Q/K norm weights.
The original cooperative variant keeps its serial FP32 sum.

## Provenance and licensing

- Upstream engine: `h3-metal` (MIT License, Copyright (c) 2026 Salvatore Sanfilippo),
  vendored at `enginetailor/models/minimax_h3/vendor/h3c/`.
- NAX / Metal 4 TensorOps (`mpp::tensor_ops`) rectangular Morton decoder and
  dynamic symmetric INT8 matmul scheduling are adapted from ccv Metal
  FlashAttention `NAMatMulKernel` and `NAInt8MatMulKernel` (BSD-3-Clause,
  Copyright (c) 2010 Liu Liu; see `h3c/THIRD_PARTY_NOTICES.md`).
- Extracted shaders carry upstream attribution in `NOTICE`.

## Qualified isolated kernels & paired AB/BA receipts (`applegpu_g17d`, 2026-12-05)

40-block alternating AB/BA runs under exclusive GPU locks
(`/tmp/enginetailor-metal.lock` and `~/.cache/enginetailor/metal-measure.lock`),
parity-checked before timing, MLX `0.32.5` on Apple M5 Ultra (`applegpu_g17d`):

| Kernel | Shape | Rust gate | MetalInfer median | MLX stock median | Median Δ (Speedup) | Paired wins | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `h3_qkv_rope_bf16_coop` | `SEQ=1024, H=24, D=128, ROPE_HALF=64, BF16` | `h3_qkv_rope_bf16` (V bit-exact) | `38.72 us` | `336.83 us` | `-88.51%` (`8.70×`) | `40/40` (`t=38.19`) | `evidence/receipts/h3_qkv_rope_bf16_vs_mlx.md` |
| `h3_gate_adaln_bf16_exact_simd` | `R=1024, W=3072, SLOTS=6, BF16` | `h3_gate_adaln_bf16` (`gr` bit-exact) | `56.76 us` | `339.65 us` | `-83.29%` (`5.98×`) | `40/40` (`t=18.70`) | `evidence/receipts/h3_gate_adaln_bf16_vs_mlx.md` |
| `h3_quantize_bf16_int8_rows` | `R=1024, W=3072, BF16 → INT8` | `h3_quantize_bf16_int8_rows` (exact `max_q_err=0`) | `16.23 us` | `149.81 us` | `-89.17%` (`9.23×`) | `40/40` (`t=14.94`) | `evidence/receipts/h3_quantize_bf16_int8_rows_vs_mlx.md` |
| `h3_gate_adaln_quantize_int8` | `R=1024, W=3072, SLOTS=6, BF16 → INT8` | `h3_gate_adaln_quantize_int8` (`gr` bit-exact) | `52.62 us` | `391.65 us` | `-86.56%` (`7.44×`) | `40/40` (`t=22.29`) | `evidence/receipts/h3_gate_adaln_quantize_int8_vs_mlx.md` |

## Remaining kernel inventory (`h3_shaders.metal`, 83 kernels total)

Rows below are **inventory notes, not performance claims** until each kernel
has a standalone host spec, parity gate, and paired receipt per `doc/measure.md`.

| Family | Count | Representative entry points | Extraction status |
| --- | ---: | --- | --- |
| Metal 4 NAX / MPP BF16 & INT8 GEMM | 20 | `h3_linear_bf16_nax_r128_morton4`, `h3_fc1_swiglu_bf16_nax_r128_morton4`, `h3_linear_int8_nax_r128`, `h3_linear_int8_grouped_local_nax_r128x128` | Pending — Metal 4 `<metal_tensor>` + C-struct args |
| Dynamic symmetric INT8 quantization | 7 | `h3_quantize_bf16_int8_rows`, `h3_quantize_bf16_int8_groups_scalar128_cached`, `h3_quantize_bf16_int8_head_major_to_rows_cached` | 1/7 extracted and qualified (`h3_quantize_bf16_int8_rows`) |
| Fused QKV projection / split / RoPE / GQA | 15 | `h3_qkv_rope_bf16_coop` (**extracted**), `h3_qkv_project_split_int8_rope_nax_r128_morton4_impl`, `h3_qk_rope_bf16_nax_inplace`, `h3_gqa_causal_bf16` | 1/15 extracted and qualified |
| Fused AdaLN / RMSNorm / LayerNorm / Gate | 18 | `h3_gate_adaln_bf16_exact_simd` (**extracted**), `h3_gate_adaln_quantize_int8`, `h3_token_pool_adaln_bf16`, `h3_token_expand_adaln_bf16` | 2/18 extracted and qualified (`h3_gate_adaln_bf16_exact_simd`, `h3_gate_adaln_quantize_int8`) |
| VAE / Audio / Elementwise support | 23 | `h3_vae_encoder_group_norm_silu_f32`, `h3_alias_free_snake_f32`, `h3_snake1d_f32`, `h3_swiglu_bf16`, `h3_euler_bf16` | Low priority unless paired win proven |

## Paired whole-machine power vs Stock MLX (`metalinfer-power-paired.v1`, `Mac17,15`)

- `h3_qkv_rope_bf16` (`evidence/receipts/h3_qkv_rope_bf16-power-vs-mlx.json`, `"valid": true`, 100% coverage):
  **`-67.4%` GPU energy** (`3.07×`),
  **`-70.7%` whole-machine energy** (`3.41×`),
  **`34.57×` total EDP improvement** vs Stock MLX `0.32.5` in the same run.
