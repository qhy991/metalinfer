# MiniMax-H3 kernel inventory (`h3-metal`)

Inventory of standalone Metal kernels from the MiniMax-H3 native lane
(`EngineTailor-internal/enginetailor/models/minimax_h3/vendor/h3c/h3_shaders.metal`,
83 `kernel void` entry points).

Per `evidence/README.md`, rows below are **inventory notes, not performance
claims**: no isolated single-kernel paired AB/BA receipt exists in this repo
for these shaders yet.

## Provenance and licensing

- Upstream engine: `h3-metal` (MIT License, Copyright (c) 2026 Salvatore Sanfilippo),
  vendored at `enginetailor/models/minimax_h3/vendor/h3c/`.
- NAX / Metal 4 TensorOps (`mpp::tensor_ops`) rectangular Morton decoder and
  dynamic symmetric INT8 matmul scheduling are adapted from ccv Metal
  FlashAttention `NAMatMulKernel` and `NAInt8MatMulKernel` (BSD-3-Clause,
  Copyright (c) 2010 Liu Liu; see `h3c/THIRD_PARTY_NOTICES.md`).
- Any kernel promoted into `kernels/gpu/` must carry both upstream attributions
  in `NOTICE`.

## Kernel families (`h3_shaders.metal`, 83 kernels)

| Family | Count | Representative entry points | Extraction status |
| --- | ---: | --- | --- |
| Metal 4 NAX / MPP BF16 & INT8 GEMM | 20 | `h3_linear_bf16_nax_r128_morton4`, `h3_fc1_swiglu_bf16_nax_r128_morton4`, `h3_linear_int8_nax_r128`, `h3_linear_int8_grouped_local_nax_r128x128` | Pending — full `kernel void` + C-struct args |
| Dynamic symmetric INT8 quantization | 7 | `h3_quantize_bf16_int8_rows`, `h3_quantize_bf16_int8_groups_scalar128_cached`, `h3_quantize_bf16_int8_head_major_to_rows_cached` | Pending — needs standalone parity + AB/BA vs MLX |
| Fused QKV projection / split / RoPE / GQA | 15 | `h3_qkv_project_split_int8_rope_nax_r128_morton4_impl`, `h3_qkv_rope_bf16_coop`, `h3_qk_rope_bf16_nax_inplace`, `h3_gqa_causal_bf16` | Pending — full `kernel void` ABI |
| Fused AdaLN / RMSNorm / LayerNorm / Gate | 18 | `h3_gate_adaln_bf16_exact_simd`, `h3_gate_adaln_quantize_int8`, `h3_token_pool_adaln_bf16`, `h3_token_expand_adaln_bf16` | Pending — high-priority DiT fusion candidates |
| VAE / Audio / Elementwise support | 23 | `h3_vae_encoder_group_norm_silu_f32`, `h3_alias_free_snake_f32`, `h3_snake1d_f32`, `h3_swiglu_bf16`, `h3_euler_bf16` | Low priority unless paired win proven |

## Why not extracted directly into `kernels/gpu/` yet

1. **ABI mismatch**: `kernels/gpu/*.metal` uses MLX `fast::metal_kernel`
   body-only format compiled through `metalinfer::wrapper::build`. `h3_shaders.metal`
   uses full `kernel void` signatures with packed C constant-buffer structs
   (`linear_args`, `int8_quant_args`) and conditional `#ifdef H3_METAL_HAS_TENSOR`
   Metal 4 `<metal_tensor>` headers.
2. **Qualification gate (`doc/measure.md`)**: Per `AGENTS.md` Rule 7, kernels
   enter `kernels/gpu/` only with a standalone host spec, a deterministic parity
   gate, and a same-condition paired benchmark receipt.
3. **Recommended first extraction targets**:
   - `h3_gate_adaln_bf16_exact_simd` (fused residual gate + AdaLN modulation)
   - `h3_qkv_rope_bf16_coop` (cooperative BF16 QKV RoPE)
   - `h3_linear_int8_nax_r128` + `h3_quantize_bf16_int8_rows` (Metal 4 NAX INT8
     dynamic GEMM, gated on Metal 4 / `applegpu_g17*` capability)
