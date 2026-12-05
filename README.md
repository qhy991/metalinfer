<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/metalinfer-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/metalinfer-banner-light.svg" />
    <img alt="MetalInfer" src="./assets/metalinfer-banner-light.svg" width="320" />
  </picture>
</p>

<p align="center">
  High-performance inference kernels for Apple Silicon GPU (Metal) &amp; Apple Neural Engine (ANE) — a standalone Metal kernel library and paired-benchmark suite (in the spirit of FlashInfer / CUTLASS for Apple Silicon).
</p>

Each kernel ships with its correctness gate and its measured comparison against
the stack it replaced. The kernels come from apxinf and EngineTailor. This repo
holds the kernels and their bench receipts. The engines keep the model graphs
that call them.

## Benchmarks

All headline comparisons benchmark **directly against stock MLX (`0.32.4`) and oMLX (`0.8.2`)** on Apple Silicon, strictly separating **isolated kernel receipts** from **engine-level reference results** per [doc/measure.md](doc/measure.md).

### 1. Isolated Kernels vs Stock MLX (Apple M5 Ultra, `applegpu_g17d`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/bench-vs-mlx-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/bench-vs-mlx-light.svg" />
    <img alt="MetalInfer Isolated Kernel Speedup vs Stock MLX 0.32.4" src="./assets/bench-vs-mlx-light.svg" width="760" />
  </picture>
</p>

- Raw 40-block AB/BA receipts (exclusive GPU lock, parity checked before timing, MLX `0.32.4–0.32.5`):
  [`h3_quantize_bf16_int8_rows`](evidence/receipts/h3_quantize_bf16_int8_rows_vs_mlx.md) (`9.23×`, 40/40),
  [`h3_qkv_rope_bf16`](evidence/receipts/h3_qkv_rope_bf16_vs_mlx.md) (`8.70×`, 40/40),
  [`h3_gate_adaln_quantize_int8`](evidence/receipts/h3_gate_adaln_quantize_int8_vs_mlx.md) (`7.44×`, 40/40),
  [`interleaved_qk_norm_rope`](evidence/receipts/interleaved_qk_norm_rope_vs_mlx.md) (`8.11×`, 40/40),
  [`gdn_fused_prep`](evidence/receipts/gdn_fused_prep_vs_mlx.md) (`6.04×`, 40/40),
  [`h3_gate_adaln_bf16`](evidence/receipts/h3_gate_adaln_bf16_vs_mlx.md) (`5.98×`, 40/40),
  [`attn_res`](evidence/receipts/attn_res_vs_mlx.md) (`5.69×`, 40/40),
  [`l2_clip_fused`](evidence/receipts/l2_clip_fused_vs_mlx.md) (`3.61×`, 40/40),
  [`moe_swiglu_scaled`](evidence/receipts/moe_swiglu_scaled_vs_mlx.md) (`3.50×`, 40/40),
  [`causal_depthwise_conv`](evidence/receipts/causal_depthwise_conv_vs_mlx.md) (`3.46×`, 40/40),
  [`sample_gumbel`](evidence/receipts/sample_gumbel_vs_mlx.md) (`2.78×`, 39/40),
  [`layer_norm_modulate_4096`](evidence/receipts/layer_norm_modulate_4096_vs_mlx.md) (`2.61×`, 40/40),
  [`gated_residual_layer_norm_modulate_4096`](evidence/receipts/gated_residual_layer_norm_modulate_4096_vs_mlx.md) (`1.93×`, 39/40),
  [`xattn_verify`](evidence/receipts/xattn_verify_vs_mlx.md) (`1.41×`, 40/40),
  [`multirow_gemv_qkv3`](evidence/receipts/multirow_gemv_qkv3_vs_mlx.md) (`1.21×`, 38/40; also [`1.85×` vs 3× separate GEMV](evidence/receipts/multirow_gemv_qkv3.md)),
  [`sample_topkp`](evidence/receipts/sample_topkp_vs_mlx.md) (`1.19×`, 40/40),
  [`moe_slot_m4_qmv_swiglu`](evidence/receipts/moe_slot_m4_qmv_swiglu_vs_mlx.md) (`1.17×`, 38/40).
- Near-parity / negative / architecture-gated receipts kept in the record for transparency:
  [`prefill_residual_rms`](evidence/receipts/prefill_residual_rms_vs_mlx.md) (`1.04×`, 21/40 vs `h + a + mx.fast.rms_norm`),
  [`packed_residual_rmsnorm`](evidence/receipts/packed_residual_rmsnorm_vs_mlx.md) (wins `-25.6%` vs two custom launches and `-4.8%` on M4 `applegpu_g16g`, gated off on M5 Ultra vs stock `mx.fast.rms_norm`),
  [`moe_slot_m4_qmv`](evidence/receipts/moe_slot_m4_qmv_vs_mlx.md) (unfused standalone `w2` without shared plan amortization).

### 2. Long-Context Decode Scaling vs oMLX 0.8.2 (Engine-Level Reference)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/bench-vs-omlx-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/bench-vs-omlx-light.svg" />
    <img alt="Long-Context Decode Scaling: MetalInfer-backed Engine vs oMLX 0.8.2" src="./assets/bench-vs-omlx-light.svg" width="760" />
  </picture>
</p>

> Additional MLX-baseline engine wins in [evidence/apxinf.md](evidence/apxinf.md) and [evidence/inkling2.md](evidence/inkling2.md): `d3-lite` GDN `fused_prep` **-17.5%** vs stock MLX on M4 (`2,705.2 ms` vs `3,278.4 ms`), `Qwen-Image` Metal 4 MPP BF16 GEMM **1.09×** on M4, and Inkling-2-Mini exact Gumbel-Max MTP sampling **~2.0×** (`151–161 tok/s` vs `~78–81 tok/s` sync fallback) at 100% token-for-token parity.

### 3. Engine-Level Reference: OpenCode Production Workload (Apple M5 Ultra 96 GB)
4 prompts, 7.3K–15.4K ctx, 512 gen tokens, same-condition run in apxinf.
These are engine results, not isolated kernel receipts.

| arm | decode mean | prefill mean |
| --- | --- | --- |
| apxinf baseline | 143.8 tok/s (6.953 ms/tok) | 4,552 tok/s |
| megakernel-zoo default (NGRAM=1) | 149.5 tok/s (6.687 ms/tok) | 1,996 tok/s |
| apxinf PR #270 BF16 lossless | 166.6 tok/s (+11.4% vs mkzoo) | 5,196 tok/s |
| apxinf PR #271 Dense Q8 | 192.1 tok/s (+28.5% vs mkzoo) | 5,494 tok/s |
| apxinf PR #271 Dense Q4 | 186.4 tok/s (+24.7% vs mkzoo) | 5,536 tok/s |

At 7.3K ctx with non-greedy sampling, baseline and #270 fall back to
`~78–81 tok/s` (1-token sync). #271 exact Gumbel-Max MTP sampling reaches
`151.4–161.0 tok/s` at 100% token-for-token parity. Full per-prompt table
and the quantization load cost (`+54 ms` for Q8/Q4, `0 ms` for BF16) are in
[evidence/inkling2.md](evidence/inkling2.md).

## What is here

Four sections. The first three are kernel lanes. The fourth is evidence.

**GPU Metal kernels.** Metal 4 `MetalPerformancePrimitives` GEMM and epilogue
fusions, plus elementwise and recurrence fusions. The strongest inherited win
over an MLX composed baseline is the d3-lite native `fused_prep` arm at
2705.2 ms against the MLX stock 3278.4 ms, a 17.5% reduction on M4
(`evidence/apxinf.md`, source `ET-TO-APXINF-MIGRATION.md:425-439` in
apxinf). That number was measured in apxinf, not in this repo. Local paired
ABBA receipts on `applegpu_g17d` include:

- `evidence/receipts/packed_residual_rmsnorm.md`: fused residual add + RMSNorm
  vs two launches, `-21.5%` mean (`-25.6%` median, `38/40` paired wins).
- `evidence/receipts/multirow_gemv_qkv3.md`: 3-way routed sliding-attention
  `in_proj` GEMV (`4x6144` BF16) vs three separate GEMV launches, `-38.09%`
  mean (`-45.89%` median, `38/40` paired wins, bit exact).

**ANE kernels.** The GPU to ANE tile exchange: `ane_tile_handoff.metal` and
`ane_tile_merge.metal`. The measured win over the closed ANEForge compiler is
the Clef ANE MLP tile at 9.30 ms against 10.57 ms at the production INT8
shape (`evidence/ane.md`, source `ANEFORGE-EVAL.md:54-66` in apxinf). That
is a system result. The apxinf arm wins through Core ML graph partitioning
and the tile exchange, not through a Metal shader. The ANE programs
themselves are ML Program packages written by the apxinf `apxinf-coreml`
crate. They are not Metal shaders. They stay with the engine that builds
them.

**inkling2 decode, verify &amp; sampling kernels.** Speculative-decode, MoE,
attention, and exact sampling kernels extracted from apxinf (`#255`, `#270`,
`#271`) and EngineTailor:

- M=4 shared-weight MoE deduplication QMV (`moe_slot_plan_m4`,
  `moe_slot_m4_qmv`, `moe_slot_m4_qmv_swiglu`)
- Multi-row exact BF16 GEMV &amp; 3-way QKV (`multirow_gemv_bf16`,
  `multirow_gemv_qkv3`) and certified Q8 g64 LM-head screen
  (`q8_screen_lm_head`, `q8_screen_select`)
- Split-KV banded / sliding-window verify attention (`xattn_pass1_rows`,
  `xattn_pass2`), flash banded attention, and top-k MoE router
- Deterministic GPU SplitMix64 Gumbel-Max speculative sampling
  (`sample_gumbel_p1`, `argmax_p2`, `sample_topkp_stats`,
  `sample_topkp_collect`, `markov_sample_p1`, `markov_sample_p2`,
  `accept_len`)

The inventory covers these families. It is not yet the full apxinf Metal
backend. `evidence/inkling2.md` lists the kernel families still pending
extraction. Each `.metal` file in `kernels/gpu/` is byte-identical to the
apxinf `#271` head at the pinned revisions.

See `evidence/inkling2.md`.

### 4. Whole-Machine Power Receipts (`metalinfer-power.v1`, Apple M5 Ultra `Mac17,15`)

Measured via `tools/power_bench.py` (`10 s` idle / `20 s` batched load / `10 s` idle, dual measurement locks, 100% sample coverage, all validity gates passed; see [doc/measure.md](doc/measure.md)):

| kernel | call time | idle GPU | load GPU | GPU energy / call | GPU EDP (J·s) | receipt |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `xattn_verify` (`ctx=4K, R=4, Hq=32`) | `106.4 us` | `13.6 mW` | `56.25 W` | `5.994 mJ` | `6.38e-07` | [JSON](evidence/receipts/xattn_verify-power.json) |
| `multirow_gemv_qkv3` (`R=4, 2048→6144`) | `17.2 us` | `8.3 mW` | `52.33 W` | `0.903 mJ` | `1.55e-08` | [JSON](evidence/receipts/multirow_gemv_qkv3-power.json) |
| `sample_gumbel_gpu` (`R=4, V=131K`) | `18.6 us` | `4.7 mW` | `22.54 W` | `0.419 mJ` | `7.77e-09` | [JSON](evidence/receipts/sample_gumbel_gpu-power.json) |

Same-run paired energy vs Stock MLX (`tools/power_bench_mlx.py`, schema `metalinfer-power-paired.v1`, 100% coverage on all 4 windows):

| kernel | latency speedup | GPU energy / call Δ | whole-machine energy / call Δ | total EDP improvement | receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| `h3_qkv_rope_bf16` | `10.13×` | `-67.4%` (`3.07×`) | **`-70.7%`** (`3.41×`) | **`34.57×`** | [JSON](evidence/receipts/h3_qkv_rope_bf16-power-vs-mlx.json) |
| `gdn_fused_prep` | `6.09×` | `-63.2%` (`2.72×`) | **`-65.3%`** (`2.88×`) | **`17.54×`** | [JSON](evidence/receipts/gdn_fused_prep-power-vs-mlx.json) |

## Quick start

### Python / MLX (zero C++ build, drop-in `mx.array` API)

```bash
pip install git+https://github.com/qhy991/metalinfer.git
```

```python
import mlx.core as mx
import metalinfer as mi

# 1. Fused residual add + RMSNorm (auto-falls back to stock MLX for unsupported shapes)
res, norm = mi.packed_residual_rmsnorm(x, delta, weight, eps=1e-5)

# 2. 3-way routed sliding-attention QKV GEMV in a single launch
qkv = mi.multirow_gemv_qkv3(w_qkv, x3, c0, c1, c2)

# 3. M=4 shared-weight MoE deduplication QMV (drop-in for mx.gather_qmm NVFP4/MXFP4)
y = mi.moe_slot_m4_qmv(x, w_q, scales, expert_indices, num_experts=64, top_k=8)

# 4. Deterministic GPU SplitMix64 Gumbel-Max & sparse top-k/top-p speculative sampling
tokens = mi.sample_gumbel(logits, seed=42, base_pos=pos, temperature=0.7)
tokens_p = mi.sample_topkp(logits, seed=42, base_pos=pos, temperature=0.7, top_p=0.95)
```

Run the paired ABBA benchmark directly against stock MLX on your Mac:

```bash
python -m metalinfer.bench --op all
# Save raw JSON + Markdown receipts (use --lock on shared workstations):
python -m metalinfer.bench --op all --save-dir evidence/receipts
```

### Rust / Native Metal (zero MLX dependency)

```bash
# Compile-check all kernels and run unit/smoke tests
cargo test --workspace

# List registered kernels and lanes
cargo run --release -p metalinfer-bench -- list

# Run a correctness gate against a host reference
cargo run --release -p metalinfer-bench -- gate multirow_gemv_qkv3
cargo run --release -p metalinfer-bench -- gate sample_topkp_collect
cargo run --release -p metalinfer-bench -- gate xattn_verify

# Run a paired ABBA GPU-timestamp benchmark and write a receipt
cargo run --release -p metalinfer-bench -- bench multirow_gemv_qkv3
```

## Design

The kernels are MSL source files. They do not build at this repo's build time.
A host library compiles them at run time into `MTLLibrary` objects. The host
library owns the device, the command queue, and the buffer bindings.

A kernel declares its contract in a small spec record: name, source, argument
layout, output shapes, and the grid and threadgroup it needs. One launcher
turns that spec into a launch. A bench binary takes a spec and a shape and
reports the paired timings.

This shape keeps two things apart. The `metal_kernel` launcher is engine
independent, so an engine can call a kernel without owning the whole runtime.
The bench harness is also engine independent, so a kernel's numbers are not
tied to one engine's model.

## Layout

```
assets/                     SVG brand kit (static & animated, dark/light/mono)
python/metalinfer/          Python MLX drop-in package & paired vs-MLX bench CLI
python/tests/               Python MLX parity test suite
crates/metalinfer/          Rust native Metal host library: device, launcher, specs
crates/metalinfer-bench/    Rust bench binary and correctness gates
kernels/gpu/                MSL shaders for the GPU (single source of truth)
kernels/ane/                MSL shaders for the GPU to ANE handoff
kernels/include/            headers shared by shaders
evidence/                   per engine measurement inventory
evidence/receipts/          raw paired samples and local bench receipts
doc/measure.md              paired benchmark and qualification contract
CONTRIBUTING.md             contributor principles and new-kernel checklist
AGENTS.md                   invariants and verification rules for AI agents
tools/                      extraction scripts
```

## Claims

Every performance claim in this repo names the device, the shape, and the
baseline. A claim without a paired sample is not a claim. Cross run speedup
arithmetic is out. See `doc/measure.md` for the contract.

Do not compare these kernels against Accelerate, the AMX, or llama.cpp unless
the comparison is same condition. No measurement of that kind exists in this
repo today.

## Contributing &amp; Principles

- Human contributors: read [CONTRIBUTING.md](CONTRIBUTING.md) and [doc/measure.md](doc/measure.md) for the kernel acceptance contract, coding standards, and step-by-step checklist.
- AI coding agents (Claude Code, Codex, Antigravity, Cursor, etc.): read [AGENTS.md](AGENTS.md) before modifying kernels, launcher code, or benchmark receipts.

## License

Apache-2.0 with MIT derived sections. `NOTICE` lists every upstream and the
revisions they come from. Carry `NOTICE` with any copy.
