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
  <img alt="Shaders" src="https://img.shields.io/badge/shaders-133%20GPU%20%2B%202%20ANE-orange.svg" />
  <img alt="Receipts" src="https://img.shields.io/badge/receipts-7%20MPS%20%C2%B7%2021%20MLX%20%C2%B7%205%20Power-brightgreen.svg" />
</p>

---

### Try it from a checkout

On Apple Silicon, use [uv](https://docs.astral.sh/uv/) to run the examples with the repository's locked dependencies.

```bash
uv run metalinfer doctor                   # Run a tiny GPU sampling check on each installed backend
uv run metalinfer list paged               # Find shaders by name
uv run python examples/python_mlx_quickstart.py
uv run python examples/python_torch_mps_quickstart.py
```

For a single Python backend or native Rust, see [Quick Start](#quick-start).
For compile checks, GPU correctness gates, examples and packaging, run [full verification](#one-command-full-verification).

### Try an existing MLX-LM checkpoint

[中文快速上手](doc/local-models.zh-CN.md) · [Local model guide](doc/local-models.md)

The optional [inference view](doc/local-models.md) shares weights with an
already loaded model. It selects measured BF16 operators, including Gated
DeltaNet between the affine projections in [Clef Flash 4-bit](evidence/checkpoints.md#clef-flash-4-bit).
It keeps stock MLX-LM calls for unsupported inputs. Start with
`uv run --locked --extra mlx-lm --python 3.12 metalinfer doctor --backend mlx-lm`.

Run `metalinfer models /path/to/models` to [find local checkpoints and
matching probes](doc/local-models.md#find-local-weights) using only file headers.
To see which layers match before measuring a local model, use
[`metalinfer inspect /path/to/checkpoint`](doc/local-models.md#share-a-loaded-model)
or `inspect_model(model)`.
Call [`optimize(model, pack=True)`](doc/local-models.md#pack-frozen-bf16-projections)
to prepare additional lossless BF16 projections for repeated decoding
with full vocabulary logits. Use `packed_nbytes(view)` to check the
extra memory. With frozen resident weights, [`pack="shared"`](doc/local-models.md#reuse-resident-weights)
can prepare the same projections in one pass. The default `optimize(model)`
shares weights without creating a second layout.

On a [Mac mini with Apple M4](evidence/checkpoints.md#mac-mini-m4-text-generation),
use `pack=True` with Qwen3-0.6B BF16 and reuse the prepared view.
For 128 input IDs and 32 greedy outputs the warm median fell from
492.99 ms to 431.38 ms in [40 pairs](evidence/receipts/qwen3_g16g_packed_stock_p128_n32_w67fe922338ff.json).
The view retained 488.76 MiB beyond the original weights. Plain
`optimize(model)` and `pack="shared"` keep the original model on M4.

On Apple M5 Ultra (`applegpu_g17d`), a warm Qwen3.5-0.8B request with
2,048 synthetic prompt IDs and 32 greedy outputs took **136.31 ms**
with the view and **158.77 ms** with MLX-LM 0.32.2, a 14.15% lower median
over [40 pairs](evidence/receipts/qwen3_5_generate_p2048_n32.json).
With packing enabled, a [separate comparison](evidence/receipts/qwen3_5_packed_stock_p32_n32.json)
at 32 input IDs and 32 greedy outputs took **83.38 ms** against **107.09 ms**
for stock MLX-LM. It used 856.51 MiB of additional persistent buffers.
See the [local checkpoint results](evidence/checkpoints.md) for D3-Lite text,
MiniCPM5, Qwen3, MiniCPM-OCR text, Qwen3-ASR text, Inkling-2 expert
slices, MiniCPM5-15B BF16 experts, Qwen4 FP8 projections and sparse attention,
and MiniMax-H3 DiT projections. Separate probes cover the
[Qwen-Image text encoder](evidence/checkpoints.md#qwen-image-mflux-text-encoder)
and [PyTorch MPS projections](evidence/checkpoints.md#pytorch-mps-projections).
For seeded top-k / top-p sampling, use [`make_sampler`](doc/local-models.md#sample-one-request)
with the existing MLX-LM generation API. For [uncapped top-p](doc/local-models.md#uncapped-top-p),
omit `top_k`. On the same D3-Lite text view, [changing the sampler alone](evidence/receipts/d3_text_nucleus_request_p128_n32.json)
reduced one warm 128-input, 32-output request from 236.78 to 112.23 ms
at temperature 1 and p=0.95. The comparison uses identical SplitMix64
settings and full-sort sampling as the control. For repeated context,
[prepare a shared prefix](doc/local-models.md#reuse-a-fixed-prompt-prefix)
and pass a fresh `prefix.fork()` to each request. To reuse a longer branch,
call [`prefix.extend(more_ids)`](doc/local-models.md#branch-a-longer-prefix).
See the [combined sampled requests](evidence/checkpoints.md#combined-sampled-requests)
for timings with and without a prepared prefix.
For ID-only greedy decoding, [prepare the output projection](doc/local-models.md#select-only-the-greedy-token).
The Qwen3.5-0.8B [incremental step](evidence/receipts/qwen3_5_head_step_p129.json)
used 145.18 MiB of additional persistent tensors and took 10.62% less time
in a paired test with a 128-token prefix and four independent calls per sample.

### At a Glance

- **Up to `20.43×` isolated kernel speedup vs stock PyTorch MPS (`2.15.0`)** on Apple M5 Ultra (`applegpu_g17d`) across **7/7 ops (40/40 paired blocks each)** — including **true zero-copy in-place `paged_kv_write` (`3.10×`, `data_ptr()` unchanged)** and direct block-table **`paged_attention_decode` (`2.32×`)**.
- **Up to `9.23×` isolated kernel speedup vs stock MLX (`0.32.4–0.32.5`)** across **18 winning kernels** (21 total paired 40-block AB/BA receipts, including `paged_attention_decode` at **`1.72×`** over `gather + mx.fast.sdpa`).
- **Up to `-70.7%` whole-machine energy / call (`34.57×` EDP)** vs stock MLX in same-run locked `ane-powermetrics` comparisons (`metalinfer-power-paired.v1`).
- **One MSL single source of truth, three zero-overhead host backends**:
  - **Python / PyTorch MPS** (`metalinfer.torch`): wraps `kernels/gpu/*.metal` via `torch.mps.compile_shader`, supporting **true zero-copy `inout` mutation** (KV-cache scatter, in-place ops) with zero C++ build step.
  - **Python / MLX** (`metalinfer`): drop-in `mx.array` API via `mx.fast.metal_kernel` with zero C++ build step.
  - **Rust / Native Metal** (`crates/metalinfer`): zero-Python `Launcher` + `KernelSpec` library, 44 correctness gates, and GPU-timestamp bench CLI.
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

This repository holds **133 GPU `.metal` shaders**, **2 ANE boundary `.metal` shaders**, and the header-only **NAX full-attention** template — strictly decoupled from model graphs, tokenizers, and serving loops.

| Lane | Evidence &amp; Inventory | Highlight Kernels |
| --- | --- | --- |
| **PyTorch MPS &amp; PagedAttention** | [evidence/pytorch-mps.md](evidence/pytorch-mps.md) | `paged_kv_write` (true zero-copy in-place, `3.10×`), `paged_attention_decode` (`2.32×` MPS / `1.72×` MLX), plus 9 fused ops up to `20.43×` vs stock PyTorch MPS |
| **General GPU, GDN &amp; DiT** | [evidence/apxinf.md](evidence/apxinf.md) | `interleaved_qk_norm_rope` (`8.11×`), `gdn_fused_prep` (`6.04×` MLX / `7.18×` MPS), `causal_depthwise_conv` (`3.46×`), `layer_norm_modulate_4096` (`2.61×`), `gated_residual_layer_norm_modulate_4096` (`1.93×`), Metal 4 MPP BF16/F16 GEMM, Steel/Q4 decode |
| **Inkling-2 Decode, MoE &amp; Sampling** | [evidence/inkling2.md](evidence/inkling2.md) | `attn_res` (`5.69×` MLX / `5.29×` MPS), `l2_clip_fused` (`3.61×`), `moe_swiglu_scaled` (`3.50×`), `sample_gumbel` (`2.78×`), `xattn_verify` (`1.41×`), `multirow_gemv_qkv3` (`1.21×` vs MLX / `1.85×` vs 3×GEMV), `moe_slot_m4_qmv_swiglu` (`1.17×`), full `#271` `loop_glue` &amp; `q8_screen_*` set, header-only `nax_full_attention` |
| **MiniMax-H3 (`h3-metal`) DiT &amp; INT8** | [evidence/minimax-h3.md](evidence/minimax-h3.md) | `h3_quantize_bf16_int8_rows` (`9.23×` MLX / `6.78×` MPS), `h3_qkv_rope_bf16` (`8.70×` MLX / `9.78×` MPS, `-70.7%` energy), `h3_gate_adaln_quantize_int8` (`7.44×` MLX / `20.43×` MPS), `h3_gate_adaln_bf16` (`5.98×`) |
| **ANE Tile Exchange** | [evidence/ane.md](evidence/ane.md) | `ane_tile_handoff.metal`, `ane_tile_merge.metal` (GPU↔ANE boundary plumbing; Core ML ML Program writer stays in `apxinf-coreml`) |

See [kernels/gpu/README.md](kernels/gpu/README.md) for the complete 132-kernel table.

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

After installing, run `metalinfer doctor --backend torch` or `metalinfer doctor --backend mlx`.
Each command runs a small GPU operation and returns a nonzero status if the requested backend is unavailable or gives an unexpected result.
Use `python -m metalinfer` in place of `metalinfer` to select a specific Python interpreter.
The shader catalog (`metalinfer list`) and source readers work without either framework.

### Python / PyTorch MPS (true in-place PagedAttention + fused ops)

Use the same dtype for keys, values and both contiguous caches. Supply one slot per token.
For decode on either backend, match the query dtype to the cache and provide one block-table row and one context length per batch item.
The wrappers check metadata without reading GPU values. Make sure nonnegative write slots and active block indices fit the physical cache and context lengths fit the block table.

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

# Run after verification with an idle GPU. Review local results before publishing.
uv run python -m metalinfer.bench_torch --op all --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

### Python / MLX (drop-in `mx.array` API)

Keep logits in FP16 or BF16 for `sample_gumbel` and pass FP16 or BF16 taps directly to `causal_depthwise_conv` on either Python backend. Both operations promote values to FP32 inside the shader.
Use `sample_gumbel` for unfiltered sampling. For top-k or nucleus filtering, choose the output that fits your next operation.

| Function | Output | Selection |
| --- | --- | --- |
| `sample_topkp_gpu` | Lazy int32 array, scalar for `[V]` and vector for `[R, V]` | Stable top-k selection and SIMD prefix scan. Keeps the token IDs on Metal. |
| `sample_topkp` | Python list, one ID per row | Sparse candidate collection with a dense fallback. For overflow with k ≤ 512 only the best k candidates per dense row reach Python. |

Both use full-vocabulary probability mass for top-p and break logit ties by lower token ID. The GPU prefix uses FP32, so a cutoff near a rounding boundary can differ from Python. The full sort costs extra memory and can be slower on peaked distributions.
Use a finite positive temperature, a positive integer or `None` for `top_k`, and `0 < top_p <= 1`.

`sample_topkp_gpu` defaults to `selection="auto"`. On `applegpu_g17d`
with MLX 0.32.5, the [bounded sampler](evidence/receipts/topk-adaptive-g17d.md)
uses a fused merge for a single FP32 row of 130560, 151936, 201024,
248100 or 248320 logits, k in {20, 40, 50, 64} and p in {0.9, 0.95, 1}.
It computes probability mass in parallel when p < 1. A vector counts as
one row. See also [k=20 at p=0.95](evidence/receipts/topk-mass-g17d.md)
and the [OCR vocabulary](evidence/receipts/topk-ocr-g17d.md).

On [Apple M4](evidence/receipts/topk-adaptive-g16g.md) (`applegpu_g16g`, MLX 0.32.5),
auto handles one FP32 row of 130560, 151936 or 248320 logits with parallel
probability sums for k in {20, 40, 64} at p=0.95 and a fused merge for
k=20 at p=1. Other bounded M4 cases keep the full sort. Use `selection="full"`
to force that path. These M4 choices exclude Pro and Max chips.

The [earlier fused paths](evidence/receipts/topk-merge-g17d.md) on
`applegpu_g17d` remain available for other MLX versions. These
cover one FP32 row at k=20, p=0.95 with 151936, 201024 or 248320 logits,
and k=40 at p=0.95 or 1 with `(rows, vocab)` of `(4, 16384)`,
`(1, 131072)` or `(4, 131072)`. MLX 0.32.5 also uses parallel sums for
the 131072-logit cases at p=0.95. Small vocabularies keep the separate reduction.
Each group keeps the best k IDs from 2,048 logits. The sampler then selects
the global top k in threadgroup memory. It computes stable ranks for top-p
and skips ranking when p = 1. The [uncapped sampler](evidence/checkpoints.md#uncapped-top-p-sampling)
uses stable radix sorting on the same architecture with MLX 0.32.5.
For one BF16, FP16 or FP32 row, `top_k=None` and 130560, 151936, 201024,
248100 or 248320 scores, the [measured (p, temperature) pairs](evidence/receipts/nucleus-g17d.md)
are (0.95, 1), (0.95, 0.6) and (0.9, 0.7). Other uncapped top-p
configurations retain the full sort by default.

| Selection | Behavior |
| --- | --- |
| `"parallel"` | Collect partial softmax denominators with the block candidates and refine near a cutoff in the original FP32 order. Uses the fused path for p=1 or vocab > 262144 and inherits its shape limits. |
| `"fused"` | Merge and sample in one dispatch for vocab > 2048, 2 ≤ k ≤ 64 and at most 8192 block candidates (`ceil(vocab / 2048) * k`). Otherwise use the blocked path. |
| `"blocked"` | [Sort the block candidates](evidence/receipts/topk-g17d.md) before sampling for vocab > 2048 and 1 < k < 2048. Otherwise use the full sort. |
| `"radix"` | Sort by byte in two passes for BF16 and FP16 or four passes for FP32. Sample in parallel when `top_k=None`, p < 1 and vocab ≤ 262144. Other shapes use the full sort. |
| `"full"` | Sort the entire vocabulary. |

Greedy and unfiltered sampling keep their dedicated paths.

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

# 5. Deterministic SplitMix64 sampling. Choose one of these calls.
tokens = mi.sample_gumbel(logits, seed=42, base_pos=pos, temperature=0.7)
device_ids = mi.sample_topkp_gpu(logits, seed=42, base_pos=pos, temperature=0.7, top_k=40, top_p=0.95)
filtered_ids = mi.sample_topkp(logits, seed=42, base_pos=pos, temperature=0.7, top_k=40, top_p=0.95)
```

```bash
# Minimal runnable MLX example
uv run python examples/python_mlx_quickstart.py

# Paired AB/BA latency benchmarks vs stock MLX (use --lock on shared workstations)
uv run python -m metalinfer.bench --op all --lock /tmp/enginetailor-metal.lock --save-dir target/receipts

# Same-run paired whole-machine power & EDP vs stock MLX
uv run python tools/power_bench_mlx.py --op h3_qkv_rope_bf16 --load-seconds 15
```

### Decode long contexts from a paged cache

MLX and PyTorch MPS accept `splits=1` (default) or 2–256 partitions in
`paged_attention_decode`. Rust exposes the two stages through
`specs::paged_attention_decode_split`. The extra FP32 buffer costs
`4 * B * Hq * splits * (D + 2)` bytes. Combining partial softmax values
can change rounding. Empty contexts give zero and invalid physical page
indices are skipped.

MLX 0.32.5 also accepts `splits="auto"` for measured BF16 shapes with
16-token pages on [Apple M4](evidence/receipts/paged-g16g.md) and
[`applegpu_g17d`](evidence/receipts/paged-g17d.md). On M4 the eight
qualified layouts use two or four partitions. The choice uses table
capacity to avoid synchronizing live lengths to the host. Keep `splits=1`
for short requests with oversized tables. See the [short-context control](evidence/receipts/paged-lengths-g17d.md)
and the [stock MLX comparison](evidence/receipts/paged-mlx-g17d.md).

### Reuse one MoE routing plan

`mi.moe_m4_swiglu_down(x, gate_up, gate_up_scales, down, down_scales, expert_indices)`
uses one plan for the interleaved gate/up projection, capped SwiGLU and down projection.
Provide activations `[R, K]` and integer expert IDs `[R, top_k]` in `[0, E)`, with
`1 <= E <= 1024`. Both packed matrices use the same expert order and format.
Input widths must be divisible by the quantization group size. The down
projection handles odd output widths. The default `routing="shared"` groups
up to four hits on each expert. Use `routing="direct"` to skip the plan when
reuse is unlikely. Both preserve repeated IDs. See [expert measurements](evidence/checkpoints.md#inkling-2-expert-projections).
Set `(bits, group_size)` to `(4, 16)` for NVFP4, `(4, 32)` for MXFP4 or `(8, 32)` for MXFP8.
The result is `[R, top_k, 1, down_width]` before weighting and combining experts.

For affine Q4, pass `bits=4, group_size=64` and the separate BF16 per-group
`gate_up_biases` and `down_biases`. The native entry point is
`specs::moe_affine_q4`. For FP4 use `fused_dot=True` to try FMA within each
four-product sum, or `False` to keep separate multiplications. The default
uses FMA for shared NVFP4 BF16 projections on MLX 0.32.5 and `applegpu_g17d`
with 384 experts, top-8 routing, 6, 8, 12 or 16 rows and the Inkling-2 projection
widths. This decision uses tensor shapes. The [correlated](evidence/receipts/inkling2_l0_r8_correlated_shared_dot.json)
and [independent](evidence/receipts/inkling2_l0_r8_independent_shared_dot.json)
routing results differ at eight rows. Native callers can opt in with `specs::with_moe_fused_dot`.
See the [mixed-format example](doc/local-models.md#inspect-inkling-2-expert-weights).

### Use routed expert projections independently

`mi.block_fp8_swiglu_down(x, gate, gate_scales, up, up_scales, down, down_scales, ids)`
consumes E4M3 bytes with FP32 scales per 128 × 128 block. It returns the
selected BF16 projections in routing order. For separate BF16 expert
matrices, call `mi.bf16_swiglu_down(x, gate, up, down, ids)`.
Both accept `routing="shared"` to group pairs by expert and reuse each
weight across up to four rows. For FP8, `vectorized=True` decodes four
adjacent E4M3 codes together. See the [decoder comparison](doc/local-models.md#measure-qwen4-operators)
for the same routes and weights. With M5 Ultra and MLX 0.32.5,
the eight-row [Qwen4 full expert bank](evidence/checkpoints.md#router-through-the-shared-expert)
uses grouped vector decoding by default. Native callers use `specs::block_fp8_moe`
or `specs::bf16_moe` with `MoeStage::SwiGLU` and `MoeStage::Down`.
The last argument selects `MoeRouting::Direct` or `MoeRouting::Slots(cap)`.
The [local FP8 comparison](evidence/checkpoints.md#qwen4-35b-a3b-fp8-expert-projections)
uses weights expanded to BF16 before timing in the MLX arm.
For MiniCPM5-15B use `mi.moe_router_sigmoid_topk` with the learned correction
and the configured scale. `mi.moe_combine_shared` reduces 8 or 16 weighted
routes in FP32 and adds a BF16 shared branch, optionally gated. See the
[indexed and partial checkpoint examples](doc/local-models.md#measure-minicpm5-experts)
for independent and repeated routes.

For the four-stream read use `mi.hyper_read`. To inject a gated
residual and read the updated streams, call `mi.hyper_add_read`.
On M5 Ultra, qualified
prefill sizes use one Metal 4 kernel for the up projection, sigmoid
and stream mixing. Pass `variant="qwen4"` to `mi.gdn_decode_step`,
`mi.gdn_prefill_inputs` and `mi.gdn_output` for Qwen4's FP32 Q/K
normalization and sigmoid output gate. Between preparation and the output
gate, `mi.gated_delta_prefill` selects eight lanes for the measured
FP32 Q/K chunk sizes on M5 Ultra. For descending top-k and
renormalization over the selected logits use `mi.moe_router_softmax_topk`.
`mi.qsa_indexer_scores` handles causal compressed-key scores. Automatic MPP
selection requires `applegpu_g17d`, MLX 0.32.5, a first query at zero and
512, 2048, 4096 or 8192 rows with one key per four rows. Other inputs use
SIMD. Explicit `implementation="mpp"` requires multiples of 32 rows and 64 keys.
For decode, combine `mi.qsa_decode_scores`, `mi.qsa_block_mask` and
`mi.qsa_gated_attention`. See
[operator inputs and local measurements](doc/local-models.md#measure-qwen4-operators).
These standalone calls do not install a model or change the MLX-LM view.

### Compare implementations on your Mac

After `./scripts/verify.sh`, run on an idle GPU with exclusive access.

```bash
uv run metalinfer tune --op all --lock /tmp/enginetailor-metal.lock
```

Use `--op auto` to test the public dispatch choices for BF16 vocabulary
projection plus sampling and for paged attention at 8192 tokens.
It times only cases where auto selects a different path from the baseline.
See the [Mac mini measurements](evidence/receipts/auto-g16g.md).

For a complete text request, use the [local MLX-LM benchmark](doc/local-models.md#measure-raw-text-through-decoded-output).
The [Mac mini results](evidence/checkpoints.md#mac-mini-m4-text-generation)
separate fresh-cache sampling from reuse of an already prepared prefix.

Use `--op sampling`, `topk`, `merge`, `mass`, `adaptive`, `nucleus`, `moe`, `packed`, `prefill`, `paged` or `paged-mlx` to narrow the run.
Sampling compares both APIs through host token IDs on dense and peaked inputs.
Top-k compares blocked and full selection inside `sample_topkp_gpu`. Merge
compares fused and blocked selection. Mass compares parallel and separate
probability reductions in the fused sampler. All three check the ordered prefix and
sampled IDs before timing batches of eight calls through `mx.eval` without
copying tokens to Python. Adaptive compares parallel mass for p < 1
or fused selection for p = 1 directly with full sorting, using 32 queued
calls per sample and the same parity checks. To run a single shape, pass
`--case ROWS VOCAB K P`.

```bash
uv run metalinfer tune --op merge --case 4 131072 40 0.95 --lock /tmp/enginetailor-metal.lock
uv run metalinfer tune --op adaptive --case 1 248320 64 0.95 --lock /tmp/enginetailor-metal.lock
```

For split KV, `paged` compares against one dispatch and `paged-mlx` compares
against the stock gather and attention sequence. Use
`--case B HQ HKV D L SPLITS` for one shape, e.g.
`uv run metalinfer tune --op paged-mlx --case 1 8 2 256 8192 32 --lock /tmp/enginetailor-metal.lock`.

MoE compares shared and separate plans. The two RMSNorm cases compare against stock MLX.
The command checks GPU availability before and after each case and saves all 40
alternating AB/BA pairs, hardware, MLX version and a source digest under `target/profiles/`.
The first time printed is the candidate median. A recommendation requires at least
30 wins and a median at least 5% lower. This local heuristic leaves runtime defaults
unchanged. Discard results with queue contention or an inflated latency floor.

### Rust / Native Metal (zero Python dependency)

```bash
# Run the native Rust quickstart example
cargo run --release --example native_quickstart -p metalinfer

# Compile-check all shaders and run workspace tests (zero warnings)
RUSTFLAGS="-D warnings" cargo test --workspace

# List lanes, 44 correctness gates, benches, and 5 power-loop targets
cargo run --release -p metalinfer-bench -- list

# Run all correctness gates or select a single kernel
cargo run --release -p metalinfer-bench -- gate all
cargo run --release -p metalinfer-bench -- gate paged_kv_write
cargo run --release -p metalinfer-bench -- gate paged_attention_decode
cargo run --release -p metalinfer-bench -- gate h3_qkv_rope_bf16

# Run a paired AB/BA GPU-timestamp benchmark
cargo run --release -p metalinfer-bench -- bench multirow_gemv_qkv3
```

For repeated launches, keep a `Launcher` per device. Call `compile` once and reuse the returned `Launch` with `encode` when the signature and template arguments are unchanged. The [native example](crates/metalinfer/examples/native_quickstart.rs) shows how to bind tensors and submit a stream.

When a caller resolves a spec each time, the launcher checks a short
specialization key and compares the full source, header and binding
signature before reusing a pipeline. In a [host-only comparison](evidence/receipts/native_cache.md),
2048 warmed cache hits took 545.40 µs with this lookup and 10240.25 µs
with the earlier launcher rebuilding the wrapper on each call.

Each stream owns one command buffer. Both `run()` and `commit()` consume
the stream. Use the timestamps returned by `run()` and create a new
stream for the next submission. For a chain of dispatches, reuse a serial compute encoder inside a scope.
All input and output bindings are refreshed for every launch. Operations
that initialize outputs close the encoder before the ordered blit.

```rust
let mut stream = launcher.device().stream();
{
    let mut batch = launcher.batch(&mut stream);
    batch.encode(&first, &inputs, &scratch, grid1, group1)?;
    batch.encode(&second, &scratch, &outputs, grid2, group2)?;
}
stream.run();
```

In a [128-dispatch comparison](evidence/receipts/native_batch.md) on
Apple M5 Ultra, median host encoding took 26.94 µs with reuse and 43.46 µs
with separate encoders. The full wall and GPU clocks were inconclusive.
See [measurement steps](doc/measure.md#native-command-encoding).

For repeated dispatches with fixed buffers and geometry, bind a compiled
launch once. The binding borrows the tensors. Their contents can change
between executions with the usual Metal synchronization. Bind again to
replace a buffer or change its shape. Kernels with metadata or output
initialization keep the indexed binding and ordered blit paths.

```rust
let bound = first.bind(&inputs, &scratch, grid1, group1)?;
let mut stream = launcher.device().stream();
{
    let mut batch = launcher.batch(&mut stream);
    batch.encode_bound(&bound)?;
    batch.encode(&second, &scratch, &outputs, grid2, group2)?;
}
stream.run();
```

With 11 inputs and 3 outputs per step, [64 dependent Gated DeltaNet
steps](evidence/receipts/native_bindings.md) took 19.82 µs of host encoding
with prebinding and 22.94 µs with individual bindings on Apple M5 Ultra.
GPU and total wall times were inconclusive.

For BF16 weights already on the device, `PreparedBf16::prepare_many`
packs multiple projections in one call. The [native preparation
comparison](evidence/receipts/native_prepare.md) measures four gate/up
pairs and excludes inference. When both original matrices stay resident
and frozen, `SharedBf16::prepare_many` reuses them for exceptional groups.
It took [1.18 ms vs 1.66 ms](evidence/receipts/native_shared.md) for
four pairs of 3584 × 1024 BF16 matrices on Apple M5 Ultra.

### One-Command Full Verification

```bash
./scripts/verify.sh
```

Runs repository integrity and power math checks, Rust tests with warnings denied, every registered Rust GPU gate, Python MLX and PyTorch MPS parity tests, synthetic MLX-LM integration tests and all three quickstart examples. The final step builds a wheel and compares its Python modules, projection settings, shaders, headers and NOTICE with this checkout.

---

## Design

All three hosts read the same Metal bodies and headers from [kernels](kernels).
The host chooses a launch from tensor metadata, then binds live tensors on each call.

| Responsibility | Implementation |
| --- | --- |
| Shared Python launch plans | [`Dispatch`](python/metalinfer/_contracts.py) describes ordered inputs, outputs, types, templates, dispatch sizes and shape bindings. [Projection plans](python/metalinfer/_projections.py) cover GEMV, SwiGLU and lossless BF16 packing and execution. |
| MLX | [`_loader.py`](python/metalinfer/_loader.py) passes the plan to `mx.fast.metal_kernel`. MLX injects shape buffers and allocates outputs. |
| PyTorch MPS | [`_mps_loader.py`](python/metalinfer/torch/_mps_loader.py) generates the Metal signature, binds explicit metadata and maps signed storage to unsigned Metal words where required. `paged_kv_write` binds the caller's mutable buffers directly. |
| Native Metal | [`KernelSpec`](crates/metalinfer/src/spec.rs) declares the native bindings. [`wrapper::build`](crates/metalinfer/src/wrapper.rs) preserves tensor indices when adding shape or stride buffers. `Launcher` encodes the command stream. |

[Projection geometry](kernels/projections.json) supplies both hosts with GEMV
tiles in `BM, BN, SM, SN, TM, TN` order, the MPP tile in `BM, BN, BK, SG`
order and the device-specific choices. Rust embeds the file at compile time.
Python reads it from the checkout or wheel. The `mlx_tm4` entries apply only
to MLX. [The contract tests](python/tests/test_contracts.py) compare the native
descriptors with Python plans, including intermediate buffers and numerical contracts.

### Numerical behavior and dispatch

`BitExactMlx` identifies paths that preserve the reference rounding order.
The GEMV reference computes each row separately. `ReorderedFp32` uses each
operator's tested tolerance. `Quantized` marks an explicit quantization or
decision-changing path. `Unspecified` makes no equivalence claim.
The native `fp_contract_off` flag can describe a local rounding constraint,
such as the rotary step in QSA. Only `exactness` describes the result.
Lossless BF16 preserves the weight bits on both Python backends. MPS fuses
the SiLU calculation and can round the result differently.

[Device policy](python/metalinfer/device.py) separates geometry choices from
version-sensitive automatic paths. For example, an unqualified automatic
paged decode runs one pass, QSA decode uses stock attention and greedy
screening uses the full projection. [Policy tests](python/tests/test_device_policy.py)
check the eligible shapes against stored measurements and exercise fallbacks.
The runtime never reads benchmark receipts.

---

## Repository Layout

```
.github/workflows/ci.yml    CI: Ubuntu integrity + wheel check, macOS Apple Silicon compile & MLX/MPS parity
assets/                     Dark/light SVG brand kit and receipt-bound benchmark charts (MPS, MLX, oMLX)
crates/metalinfer/          Pure-Rust native Metal host library (Device, Launcher, shapes, specs, examples)
crates/metalinfer-bench/    Rust CLI: catalog, 44 correctness gates, AB/BA GPU-timestamp bench, power-loop
python/metalinfer/          Zero-build Python package: MLX backend, PyTorch MPS backend (metalinfer.torch),
                            paired vs-MLX and vs-PyTorch-MPS bench CLIs
python/tests/               Numerical parity, optional MLX-LM, package and measurement tests
examples/                   Minimal runnable MLX and PyTorch MPS quickstarts
kernels/projections.json    Shared projection geometry and architecture-specific layouts
kernels/gpu/                133 GPU MSL kernel bodies (single source of truth)
kernels/ane/                2 GPU↔ANE tile-exchange MSL kernels
kernels/include/            Shared MSL headers (limits, Steel/NAX attention, Metal 4 MPP)
evidence/                   Per-engine evidence inventories (pytorch-mps, apxinf, inkling2, minimax-h3, ane)
evidence/receipts/          Paired MPS, MLX, native, local checkpoint, tuning and power receipts
tools/                      Power harnesses (power.py, power_bench.py, power_bench_mlx.py), check_repo.py,
                            generate_bench_charts.py, extraction scripts, hermetic power tests
scripts/verify.sh           One-command full verification gate
doc/local-models.md         Optional inference view and offline checkpoint measurements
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
