<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/metalinfer-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/metalinfer-banner-light.svg" />
    <img alt="MetalInfer" src="./assets/metalinfer-banner-light.svg" width="320" />
  </picture>
</p>

<p align="center">
  <strong>High-performance inference kernels for Apple Silicon GPU (Metal) &amp; ANE</strong><br/>
  Single-source MSL kernel library with zero-build <strong>PyTorch MPS</strong> (including true in-place PagedAttention), <strong>MLX</strong> drop-in, and pure-<strong>Rust</strong> native Metal backends.
</p>

<p align="center">
  <a href="https://github.com/qhy991/metalinfer/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/qhy991/metalinfer/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0%20%2F%20MIT-blue.svg" /></a>
  <img alt="Platform" src="https://img.shields.io/badge/Apple%20Silicon-Metal%203%2B%20%26%204-black.svg" />
  <img alt="Backends" src="https://img.shields.io/badge/backends-PyTorch%20MPS%20%C2%B7%20MLX%20%C2%B7%20Rust-111827.svg" />
  <img alt="Shaders" src="https://img.shields.io/badge/shaders-85%20GPU%20%2B%202%20ANE-orange.svg" />
  <img alt="Receipts" src="https://img.shields.io/badge/receipts-7%20MPS%20%C2%B7%2021%20MLX%20%C2%B7%205%20Power-brightgreen.svg" />
</p>

---

### At a Glance

- **Up to `20.43×` isolated kernel speedup vs stock PyTorch MPS (`2.15.0`)** on Apple M5 Ultra (`applegpu_g17d`) across **7/7 ops (40/40 paired blocks each)** — including **true zero-copy in-place `paged_kv_write` (`3.10×`, `data_ptr()` unchanged)** and direct block-table **`paged_attention_decode` (`2.32×`)**.
- **Up to `9.23×` isolated kernel speedup vs stock MLX (`0.32.4–0.32.5`)** across **18 winning kernels** (21 total paired 40-block AB/BA receipts, including `paged_attention_decode` at **`1.72×`** over `gather + mx.fast.sdpa`).
- **Up to `-70.7%` whole-machine energy / call (`34.57×` EDP)** vs stock MLX in same-run locked `ane-powermetrics` comparisons (`metalinfer-power-paired.v1`).
- **One MSL single source of truth, three zero-overhead host backends**:
  - **Python / PyTorch MPS** (`metalinfer.torch`): wraps `kernels/gpu/*.metal` via `torch.mps.compile_shader`, supporting **true zero-copy `inout` mutation** (KV-cache scatter, in-place ops) with zero C++ build step.
  - **Python / MLX** (`metalinfer`): drop-in `mx.array` API via `mx.fast.metal_kernel` with zero C++ build step.
  - **Rust / Native Metal** (`crates/metalinfer`): zero-Python `Launcher` + `KernelSpec` library, 15 correctness gates, and GPU-timestamp bench CLI.
- **Measurement-first discipline** ([doc/measure.md](doc/measure.md)): every claim names device, shape, baseline, and raw receipt; near-parity and negative controls stay in the record; enforced by CI and `tools/check_repo.py`.

---

## Benchmarks

All headline comparisons benchmark **directly against stock PyTorch MPS (`2.15.0`), stock MLX (`0.32.4–0.32.5`), and oMLX (`0.8.2`)** on Apple Silicon, strictly separating **isolated single-kernel receipts** (§1–§3) from **engine-level reference results** (§4–§5) per [doc/measure.md](doc/measure.md).

### 1. Isolated Kernels vs Stock PyTorch MPS (Apple M5 Ultra, `applegpu_g17d`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/bench-vs-torch-mps-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/bench-vs-torch-mps-light.svg" />
    <img alt="MetalInfer Isolated Kernel Speedup vs Stock PyTorch MPS" src="./assets/bench-vs-torch-mps-light.svg" width="760" />
  </picture>
</p>

All 7 PyTorch MPS receipts below reuse the exact same `kernels/gpu/*.metal` bodies via `torch.mps.compile_shader` (40 alternating AB/BA blocks under exclusive GPU locks, parity verified before timing; see [evidence/pytorch-mps.md](evidence/pytorch-mps.md)):

| Kernel | Domain | Shape | `metalinfer.torch` (med) | PyTorch MPS stock (med) | Speedup (Δ) | Wins | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `h3_gate_adaln_quantize_int8` | DiT + INT8 | `R=1024, W=3072, BF16→INT8` | `36.16 us` | `738.86 us` | **`20.43×`** (`-95.1%`) | `40/40` | [receipt](evidence/receipts/h3_gate_adaln_quantize_int8_vs_torch_mps.md) |
| `h3_qkv_rope_bf16` | DiT / Attn | `SEQ=1024, H=24, D=128, BF16` | `57.95 us` | `566.50 us` | **`9.78×`** (`-89.8%`) | `40/40` | [receipt](evidence/receipts/h3_qkv_rope_bf16_vs_torch_mps.md) |
| `gdn_fused_prep` | GDN / SSM | `T=512, C=6144, S=4, BF16` | `34.66 us` | `248.84 us` | **`7.18×`** (`-86.1%`) | `40/40` | [receipt](evidence/receipts/gdn_fused_prep_vs_torch_mps.md) |
| `h3_quantize_bf16_int8_rows` | INT8 Quant | `R=1024, W=3072, BF16→INT8` | `22.00 us` | `149.04 us` | **`6.78×`** (`-85.2%`) | `40/40` | [receipt](evidence/receipts/h3_quantize_bf16_int8_rows_vs_torch_mps.md) |
| `attn_res` | Attention | `R=256, NS=3, Q=2, H=2048, F32` | `18.96 us` | `100.35 us` | **`5.29×`** (`-81.1%`) | `40/40` | [receipt](evidence/receipts/attn_res_vs_torch_mps.md) |
| `paged_kv_write` (**in-place**) | Paged KV | `T=64, 512×16 pool, Hkv=8, D=128` | `9.95 us` | `30.88 us` | **`3.10×`** (`-67.8%`) | `40/40` | [receipt](evidence/receipts/paged_kv_write_vs_torch_mps.md) |
| `paged_attention_decode` | Paged Attn | `B=4, Hq=32, Hkv=4, ctx=2048, BF16` | `113.36 us` | `262.93 us` | **`2.32×`** (`-56.9%`) | `40/40` | [receipt](evidence/receipts/paged_attention_decode_vs_torch_mps.md) |

> **Why PyTorch MPS for PagedAttention?** `mx.fast.metal_kernel` executes inside MLX's pure-functional lazy DAG (allocated outputs only, no in-place `inout` buffer mutation). Both **PyTorch MPS** (`metalinfer.torch`) and **Rust Native Metal** bind mutable `device T*` buffers directly, enabling zero-copy in-place KV-cache scatter (`paged_kv_write`, `data_ptr()` unchanged) while sharing the exact same `.metal` kernels with MLX.

---

### 2. Isolated Kernels vs Stock MLX (Apple M5 Ultra, `applegpu_g17d`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/bench-vs-mlx-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/bench-vs-mlx-light.svg" />
    <img alt="MetalInfer Isolated Kernel Speedup vs Stock MLX" src="./assets/bench-vs-mlx-light.svg" width="760" />
  </picture>
</p>

All 21 isolated MLX receipts below were measured under exclusive GPU locks (40 alternating AB/BA blocks, parity verified before timing):

| Kernel | Domain | Shape | MetalInfer (med) | MLX stock (med) | Speedup (Δ) | Wins | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `h3_quantize_bf16_int8_rows` | INT8 Quant | `R=1024, W=3072, BF16→INT8` | `16.23 us` | `149.81 us` | **`9.23×`** (`-89.2%`) | `40/40` | [receipt](evidence/receipts/h3_quantize_bf16_int8_rows_vs_mlx.md) |
| `h3_qkv_rope_bf16` | DiT / Attn | `SEQ=1024, H=24, D=128, BF16` | `38.72 us` | `336.83 us` | **`8.70×`** (`-88.5%`) | `40/40` | [receipt](evidence/receipts/h3_qkv_rope_bf16_vs_mlx.md) |
| `interleaved_qk_norm_rope` | DiT / Attn | `B=1, L=1024, H=24, D=128, BF16` | `56.07 us` | `454.83 us` | **`8.11×`** (`-87.7%`) | `40/40` | [receipt](evidence/receipts/interleaved_qk_norm_rope_vs_mlx.md) |
| `h3_gate_adaln_quantize_int8` | DiT + INT8 | `R=1024, W=3072, BF16→INT8` | `52.62 us` | `391.65 us` | **`7.44×`** (`-86.6%`) | `40/40` | [receipt](evidence/receipts/h3_gate_adaln_quantize_int8_vs_mlx.md) |
| `gdn_fused_prep` | GDN / SSM | `T=512, C=6144, S=4, BF16` | `32.10 us` | `193.85 us` | **`6.04×`** (`-83.4%`) | `40/40` | [receipt](evidence/receipts/gdn_fused_prep_vs_mlx.md) |
| `h3_gate_adaln_bf16` | DiT / Norm | `R=1024, W=3072, BF16` | `56.76 us` | `339.65 us` | **`5.98×`** (`-83.3%`) | `40/40` | [receipt](evidence/receipts/h3_gate_adaln_bf16_vs_mlx.md) |
| `attn_res` | Attention | `R=256, NS=3, Q=2, H=2048, F32` | `15.62 us` | `88.87 us` | **`5.69×`** (`-82.4%`) | `40/40` | [receipt](evidence/receipts/attn_res_vs_mlx.md) |
| `l2_clip_fused` | Attention | `B=1, L=512, H=32, D=128, F32` | `19.64 us` | `70.98 us` | **`3.61×`** (`-72.3%`) | `40/40` | [receipt](evidence/receipts/l2_clip_fused_vs_mlx.md) |
| `moe_swiglu_scaled` | MoE | `P=256, I=768, E=64, BF16` | `11.39 us` | `39.82 us` | **`3.50×`** (`-71.4%`) | `40/40` | [receipt](evidence/receipts/moe_swiglu_scaled_vs_mlx.md) |
| `causal_depthwise_conv` | GDN / Conv | `B=1, L=512, C=6144, K=4, BF16` | `26.28 us` | `90.86 us` | **`3.46×`** (`-71.1%`) | `40/40` | [receipt](evidence/receipts/causal_depthwise_conv_vs_mlx.md) |
| `sample_gumbel` | Sampling | `R=4, V=131K, T=0.7, F32` | `38.14 us` | `105.98 us` | **`2.78×`** (`-64.0%`) | `39/40` | [receipt](evidence/receipts/sample_gumbel_vs_mlx.md) |
| `layer_norm_modulate_4096` | DiT / Norm | `B=1, T=1024, D=4096, BF16` | `19.04 us` | `49.62 us` | **`2.61×`** (`-61.6%`) | `40/40` | [receipt](evidence/receipts/layer_norm_modulate_4096_vs_mlx.md) |
| `gated_residual_layer_norm_modulate_4096` | DiT / Norm | `B=1, T=1024, D=4096, BF16` | `54.72 us` | `105.78 us` | **`1.93×`** (`-48.3%`) | `39/40` | [receipt](evidence/receipts/gated_residual_layer_norm_modulate_4096_vs_mlx.md) |
| `paged_attention_decode` | Paged Attn | `B=4, Hq=32, Hkv=4, ctx=2048, BF16` | `62.03 us` | `106.70 us` | **`1.72×`** (`-41.9%`) | `40/40` | [receipt](evidence/receipts/paged_attention_decode_vs_mlx.md) |
| `xattn_verify` | Attention | `ctx=4K, R=4, Hq=32, BF16` | `123.38 us` | `174.34 us` | **`1.41×`** (`-29.2%`) | `40/40` | [receipt](evidence/receipts/xattn_verify_vs_mlx.md) |
| `multirow_gemv_qkv3` | GEMV | `R=4, 2048→6144, BF16` | `30.80 us` | `37.26 us` | **`1.21×`** (`-17.4%`) | `38/40` | [receipt](evidence/receipts/multirow_gemv_qkv3_vs_mlx.md) · [vs 3×GEMV](evidence/receipts/multirow_gemv_qkv3.md) |
| `sample_topkp` | Sampling | `R=4, V=131K, top_p=0.95, F32` | `396.63 us` | `472.87 us` | **`1.19×`** (`-16.1%`) | `40/40` | [receipt](evidence/receipts/sample_topkp_vs_mlx.md) |
| `moe_slot_m4_qmv_swiglu` | MoE | `R=6, E=64, K=8, NVFP4` | `74.13 us` | `86.58 us` | **`1.17×`** (`-14.4%`) | `38/40` | [receipt](evidence/receipts/moe_slot_m4_qmv_swiglu_vs_mlx.md) |

<details>
<summary><strong>Near-parity &amp; negative / architecture-gated controls (3 receipts kept for transparency)</strong></summary>

| Kernel | Status | Shape | MetalInfer (med) | MLX stock (med) | Speedup (Δ) | Wins | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `prefill_residual_rms` | near-parity | `R=512, D=2048, F32` | `18.36 us` | `19.14 us` | `1.04×` (`-4.1%`) | `21/40` | [receipt](evidence/receipts/prefill_residual_rms_vs_mlx.md) |
| `moe_slot_m4_qmv` | negative | `R=6, E=64, K=8, NVFP4 (unfused w2)` | `43.15 us` | `38.81 us` | `0.90×` (`+11.2%`) | `5/40` | [receipt](evidence/receipts/moe_slot_m4_qmv_vs_mlx.md) |
| `packed_residual_rmsnorm` | gated | `width=2048, BF16 (M4 win; M5 gated off)` | `11.77 us` | `8.51 us` | `0.72×` (`+38.4%`) | `11/40` | [receipt](evidence/receipts/packed_residual_rmsnorm_vs_mlx.md) |

</details>

---

### 3. Whole-Machine Power &amp; Energy-Delay Product (`Mac17,15`, macOS `27.2.1`)

Measured under dual measurement locks with `ane-powermetrics` (`100 ms` cadence, `100%` sample coverage on every window, idle GPU `4.7–13.6 mW`, all four validity gates passing; see [doc/measure.md](doc/measure.md)).

#### Same-Run Paired Energy vs Stock MLX (`tools/power_bench_mlx.py`, `metalinfer-power-paired.v1`)

| Kernel | Latency speedup | GPU energy / call Δ | Whole-machine energy / call Δ | Total EDP improvement | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| `h3_qkv_rope_bf16` | `10.13×` | `-67.4%` (`3.07×`) | **`-70.7%`** (`3.41×`) | **`34.57×`** | [JSON](evidence/receipts/h3_qkv_rope_bf16-power-vs-mlx.json) |
| `gdn_fused_prep` | `6.09×` | `-63.2%` (`2.72×`) | **`-65.3%`** (`2.88×`) | **`17.54×`** | [JSON](evidence/receipts/gdn_fused_prep-power-vs-mlx.json) |

#### Standalone Batched GPU Load (`tools/power_bench.py`, `metalinfer-power.v1`)

| Kernel | Call time | Idle GPU | Load GPU | GPU energy / call | GPU EDP (J·s) | Receipt |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `xattn_verify` (`ctx=4K, R=4, Hq=32`) | `106.4 us` | `13.6 mW` | `56.25 W` | `5.994 mJ` | `6.38e-07` | [JSON](evidence/receipts/xattn_verify-power.json) |
| `multirow_gemv_qkv3` (`R=4, 2048→6144`) | `17.2 us` | `8.3 mW` | `52.33 W` | `0.903 mJ` | `1.55e-08` | [JSON](evidence/receipts/multirow_gemv_qkv3-power.json) |
| `sample_gumbel_gpu` (`R=4, V=131K`) | `18.6 us` | `4.7 mW` | `22.54 W` | `0.419 mJ` | `7.77e-09` | [JSON](evidence/receipts/sample_gumbel_gpu-power.json) |

---

### 4. Long-Context Decode Scaling vs oMLX 0.8.2 (Engine-Level Reference)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/bench-vs-omlx-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/bench-vs-omlx-light.svg" />
    <img alt="Long-Context Decode Scaling: MetalInfer-backed Engine vs oMLX 0.8.2" src="./assets/bench-vs-omlx-light.svg" width="760" />
  </picture>
</p>

> Additional engine-level MLX-baseline references in [evidence/apxinf.md](evidence/apxinf.md) and [evidence/inkling2.md](evidence/inkling2.md): `d3-lite` GDN `fused_prep` **-17.5%** on M4 (`2,705.2 ms` vs `3,278.4 ms`), `Qwen-Image` Metal 4 MPP BF16 GEMM **1.09×** on M4, and Inkling-2-Mini exact Gumbel-Max MTP sampling **~2.0×** (`151–161 tok/s` vs `~78–81 tok/s` sync fallback) at 100% token-for-token parity.

### 5. OpenCode Production Workload (Engine-Level Reference, Apple M5 Ultra 96 GB)

4 prompts, 7.3K–15.4K ctx, 512 gen tokens, same-condition run in `apxinf`. These are engine results, not isolated single-kernel receipts.

| Arm | Decode mean | Prefill mean |
| --- | --- | --- |
| `apxinf` baseline | 143.8 tok/s (6.953 ms/tok) | 4,552 tok/s |
| `megakernel-zoo` default (`NGRAM=1`) | 149.5 tok/s (6.687 ms/tok) | 1,996 tok/s |
| `apxinf` PR `#270` BF16 lossless | 166.6 tok/s (+11.4% vs mkzoo) | 5,196 tok/s |
| `apxinf` PR `#271` Dense Q8 | 192.1 tok/s (+28.5% vs mkzoo) | 5,494 tok/s |
| `apxinf` PR `#271` Dense Q4 | 186.4 tok/s (+24.7% vs mkzoo) | 5,536 tok/s |

At 7.3K ctx with non-greedy sampling, baseline and `#270` fall back to `~78–81 tok/s` (1-token sync); `#271` exact Gumbel-Max MTP sampling reaches `151.4–161.0 tok/s` at 100% token-for-token parity. Full per-prompt table and load costs are in [evidence/inkling2.md](evidence/inkling2.md).

---

## Kernel Lanes &amp; Evidence

This repository holds **85 GPU `.metal` shaders**, **2 ANE boundary `.metal` shaders**, and the header-only **NAX full-attention** template — strictly decoupled from model graphs, tokenizers, and serving loops.

| Lane | Evidence &amp; Inventory | Highlight Kernels |
| --- | --- | --- |
| **PyTorch MPS &amp; PagedAttention** | [evidence/pytorch-mps.md](evidence/pytorch-mps.md) | `paged_kv_write` (true zero-copy in-place, `3.10×`), `paged_attention_decode` (`2.32×` MPS / `1.72×` MLX), plus 9 fused ops up to `20.43×` vs stock PyTorch MPS |
| **General GPU, GDN &amp; DiT** | [evidence/apxinf.md](evidence/apxinf.md) | `interleaved_qk_norm_rope` (`8.11×`), `gdn_fused_prep` (`6.04×` MLX / `7.18×` MPS), `causal_depthwise_conv` (`3.46×`), `layer_norm_modulate_4096` (`2.61×`), `gated_residual_layer_norm_modulate_4096` (`1.93×`), Metal 4 MPP BF16/F16 GEMM, Steel/Q4 decode |
| **Inkling-2 Decode, MoE &amp; Sampling** | [evidence/inkling2.md](evidence/inkling2.md) | `attn_res` (`5.69×` MLX / `5.29×` MPS), `l2_clip_fused` (`3.61×`), `moe_swiglu_scaled` (`3.50×`), `sample_gumbel` (`2.78×`), `xattn_verify` (`1.41×`), `multirow_gemv_qkv3` (`1.21×` vs MLX / `1.85×` vs 3×GEMV), `moe_slot_m4_qmv_swiglu` (`1.17×`), full `#271` `loop_glue` &amp; `q8_screen_*` set, header-only `nax_full_attention` |
| **MiniMax-H3 (`h3-metal`) DiT &amp; INT8** | [evidence/minimax-h3.md](evidence/minimax-h3.md) | `h3_quantize_bf16_int8_rows` (`9.23×` MLX / `6.78×` MPS), `h3_qkv_rope_bf16` (`8.70×` MLX / `9.78×` MPS, `-70.7%` energy), `h3_gate_adaln_quantize_int8` (`7.44×` MLX / `20.43×` MPS), `h3_gate_adaln_bf16` (`5.98×`) |
| **ANE Tile Exchange** | [evidence/ane.md](evidence/ane.md) | `ane_tile_handoff.metal`, `ane_tile_merge.metal` (GPU↔ANE boundary plumbing; Core ML ML Program writer stays in `apxinf-coreml`) |

See [kernels/gpu/README.md](kernels/gpu/README.md) for the complete 85-kernel table.

---

## Quick Start

The MLX package exposes four Inkling-2 operators independently of the model:
`flash_banded_attention` handles grouped BF16 prefill with relative bias and
sink logits, `wide_gemv` projects up to 16 BF16 rows, `route_topk` uses bias for
selection but not weighting, and `rms_norm_fused` preserves the requested
compute and output precision. `metalinfer.loopmix` and `metalinfer.short_conv`
provide the associated stateful-layer operations. The caller owns cache updates
and chooses how many verified tokens to retain.

Install only the backend(s) you need — zero C++ build step:

```bash
pip install "metalinfer[torch] @ git+https://github.com/qhy991/metalinfer.git"  # PyTorch MPS
pip install "metalinfer[mlx] @ git+https://github.com/qhy991/metalinfer.git"    # MLX
pip install "metalinfer[all] @ git+https://github.com/qhy991/metalinfer.git"    # Both
```

### Python / PyTorch MPS (true in-place PagedAttention + fused ops)

```python
import torch
import metalinfer.torch as mit

# 1. True zero-copy in-place PagedAttention KV-cache update (3.10x vs stock MPS)
#    k_cache / v_cache are mutated in place (data_ptr() unchanged)
mit.paged_kv_write(key, val, k_cache, v_cache, slot_mapping)

# 2. Direct block-table online-softmax GQA PagedAttention decode (2.32x vs stock MPS)
attn_out = mit.paged_attention_decode(q, k_cache, v_cache, block_table, context_lens)

# 3. Fused DiT / GDN / INT8 ops from the exact same MSL kernels (up to 20.43x vs stock MPS)
res, x_int8, scales = mit.h3_gate_adaln_quantize_int8(residual, branch, gate_mod, row_map, weight, norm_mod)
q, k, v = mit.h3_qkv_rope_bf16(qkv, q_weight, k_weight, rope_cos, rope_sin, num_heads=24)
```

```bash
# Minimal runnable PyTorch MPS example
uv run python examples/python_torch_mps_quickstart.py

# Paired AB/BA latency benchmarks vs stock PyTorch MPS
python -m metalinfer.bench_torch --op all --save-dir evidence/receipts
```

### Python / MLX (drop-in `mx.array` API)

```python
import mlx.core as mx
import metalinfer as mi

# 1. Dynamic per-row symmetric BF16 -> INT8 quantization (9.23x vs stock MLX)
q, scales = mi.h3_quantize_bf16_int8_rows(x)

# 2. Cooperative BF16 QKV split + Q/K RMSNorm + split-half RoPE (8.70x, -70.7% energy)
q, k, v = mi.h3_qkv_rope_bf16(qkv, q_weight, k_weight, rope_cos, rope_sin, num_heads=24)

# 3. Direct block-table GQA PagedAttention decode (1.72x vs gather + mx.fast.sdpa)
attn_out = mi.paged_attention_decode(q, k_cache, v_cache, block_table, context_lens)

# 4. Fused Gated-DeltaNet operand chain: conv + SiLU + QKV split + L2 norm (6.04x)
q, k, v = mi.gdn_fused_prep(x, conv_w, num_k_heads=16, num_v_heads=16, head_k_dim=128, head_v_dim=128)

# 5. Deterministic GPU SplitMix64 Gumbel-Max & sparse top-k/top-p speculative sampling (2.78x)
tokens = mi.sample_gumbel(logits, seed=42, base_pos=pos, temperature=0.7)
```

```bash
# Minimal runnable MLX example
uv run python examples/python_mlx_quickstart.py

# Paired AB/BA latency benchmarks vs stock MLX (use --lock on shared workstations)
python -m metalinfer.bench --op all --save-dir evidence/receipts

# Same-run paired whole-machine power & EDP vs stock MLX
uv run python tools/power_bench_mlx.py --op h3_qkv_rope_bf16 --load-seconds 15
```

### Rust / Native Metal (zero Python dependency)

```bash
# Run the native Rust quickstart example
cargo run --release --example native_quickstart -p metalinfer

# Compile-check all shaders and run workspace tests (zero warnings)
RUSTFLAGS="-D warnings" cargo test --workspace

# List lanes, 15 correctness gates, benches, and 5 power-loop targets
cargo run --release -p metalinfer-bench -- list

# Run correctness gates against host references
cargo run --release -p metalinfer-bench -- gate paged_kv_write
cargo run --release -p metalinfer-bench -- gate paged_attention_decode
cargo run --release -p metalinfer-bench -- gate h3_qkv_rope_bf16

# Run a paired AB/BA GPU-timestamp benchmark
cargo run --release -p metalinfer-bench -- bench multirow_gemv_qkv3
```

### One-Command Full Verification

```bash
./scripts/verify.sh
```

Runs `tools/check_repo.py`, `tools/test_power.py` (8 tests), `RUSTFLAGS="-D warnings" cargo test --workspace`, all 15 Rust GPU gates, all 28 Python MLX + PyTorch MPS parity tests, all 3 quickstart examples (MLX, PyTorch MPS, Rust native), and `uv build --wheel`.

---

## Design

The kernels are MSL source files (`kernels/gpu/*.metal`, `kernels/ane/*.metal`, `kernels/include/*.h`). They are **never duplicated** in Rust or Python and compile at run time into `MTLLibrary` / `MTLComputePipelineState` objects.

- **Rust (`crates/metalinfer`)**: a kernel declares a `KernelSpec` (name, source, argument layout, output shapes, template args) and workload dimensions live in one module (`metalinfer::shapes`). `wrapper::build` generates the `[[kernel]]` signature preserving indexed strided/atomic `Binding` invariants, and `Launcher` compiles &amp; encodes onto a Metal command stream.
- **Python / PyTorch MPS (`python/metalinfer/torch`)**: `_mps_loader.py` reads the exact same `.metal` bodies via `_paths.py`, wraps them with `const` / mutable `inout` buffer parameters, caches scalar MPS buffers (`scalar_f32` / `scalar_i32`) to avoid per-call CPU→MPS sync stalls, and compiles via `torch.mps.compile_shader`.
- **Python / MLX (`python/metalinfer`)**: `_loader.py` reads the exact same `.metal` bodies (bundled into the wheel under `metalinfer/_kernels/`) and compiles them through `mx.fast.metal_kernel` with zero C++ build step.

This separation keeps kernels engine-independent and benchmark receipts decoupled from any single model graph.

---

## Repository Layout

```
.github/workflows/ci.yml    CI: Ubuntu integrity + wheel check, macOS Apple Silicon compile & MLX/MPS parity
assets/                     Dark/light SVG brand kit and receipt-bound benchmark charts (MPS, MLX, oMLX)
crates/metalinfer/          Pure-Rust native Metal host library (Device, Launcher, shapes, specs, examples)
crates/metalinfer-bench/    Rust CLI: catalog, 15 correctness gates, AB/BA GPU-timestamp bench, power-loop
python/metalinfer/          Zero-build Python package: MLX backend, PyTorch MPS backend (metalinfer.torch),
                            paired vs-MLX and vs-PyTorch-MPS bench CLIs
python/tests/               28 Python numerical parity tests (21 MLX + 7 PyTorch MPS groups / 11 MPS ops)
examples/                   Minimal runnable MLX and PyTorch MPS quickstarts
kernels/gpu/                85 GPU MSL kernel bodies (single source of truth)
kernels/ane/                2 GPU↔ANE tile-exchange MSL kernels
kernels/include/            Shared MSL headers (limits, Steel/NAX attention, Metal 4 MPP)
evidence/                   Per-engine evidence inventories (pytorch-mps, apxinf, inkling2, minimax-h3, ane)
evidence/receipts/          7 vs-MPS, 21 vs-MLX, 2 native Rust, and 5 valid power receipts (JSON + MD)
tools/                      Power harnesses (power.py, power_bench.py, power_bench_mlx.py), check_repo.py,
                            generate_bench_charts.py, extraction scripts, hermetic power tests
scripts/verify.sh           One-command full verification gate
doc/measure.md              Binding paired-benchmark and power-receipt qualification contract
CONTRIBUTING.md             Contributor principles and new-kernel checklist
AGENTS.md                   Invariants and verification rules for AI coding agents
```

---

## Measurement Contract &amp; Claims

Every performance or power claim in this repository names the device, shape, baseline, and raw receipt path. A claim without a paired sample is not a claim; cross-run speedup arithmetic is forbidden; invalid power receipts (`"valid": false`) are rejected by `tools/check_repo.py`. See [doc/measure.md](doc/measure.md).

Do not compare these kernels against Accelerate, AMX, or `llama.cpp` unless measured under identical conditions. No measurement of that kind exists in this repository today.

## Contributing &amp; AI Agents

- **Human contributors**: read [CONTRIBUTING.md](CONTRIBUTING.md) and [doc/measure.md](doc/measure.md) for coding standards and the new-kernel qualification checklist.
- **AI coding agents**: read [AGENTS.md](AGENTS.md) before modifying kernels, launcher code, or benchmark receipts.

## License

Apache-2.0 with MIT and BSD-3-Clause derived sections. [NOTICE](NOTICE) lists every upstream source and revision; carry `NOTICE` with any copy.
