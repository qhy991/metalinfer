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

All numbers strictly separate **isolated kernel receipts** (measured in this repo with 40 alternating AB/BA blocks and Metal GPU timestamps) from **engine/system-level results** (measured in `apxinf`). See [doc/measure.md](doc/measure.md) for the measurement contract.

### 1. Isolated Kernel Receipts (Paired ABBA, GPU Timestamps, `applegpu_g17d` / M5 Ultra)

| Kernel | Shape &amp; Dtype | Baseline | MetalInfer (Median) | Baseline (Median) | Speedup (Median / Mean) | Paired Wins | Parity | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `multirow_gemv_qkv3` | `R=4, K=2048, OUT=6144` BF16 | 3× `multirow_gemv_bf16` | **33.29 us** | 61.52 us | **-45.89%** (`1.85×`) / `-38.09%` | 38/40 (`t=6.20`) | Bit exact (24,576/24,576) | [receipt](evidence/receipts/multirow_gemv_qkv3.md) |
| `packed_residual_rmsnorm` | `width=2048` BF16 | `add_bf16` + `rmsnorm_bf16` | **8.42 us** | 11.33 us | **-25.6%** (`1.35×`) / `-21.5%` | 38/40 (`t=5.05`) | Bit exact (2,048/2,048) | [receipt](evidence/receipts/packed_residual_rmsnorm.md) |

### 2. Engine-Level &amp; System-Level Reference Results (Measured in `apxinf`)

> These rows reflect full-engine workloads combining multiple kernels and scheduling; per `doc/measure.md`, do not cite them as isolated single-kernel speedups.

| Workload / Kernel Group | Device | Baseline | MetalInfer-backed Engine | Delta | Parity / Notes | Evidence |
| --- | --- | --- | --- | ---: | --- | --- |
| Inkling-2-Mini lossless BF16 decode (`moe_slot_m4` + `qkv3` + `xattn`) | M5 Ultra 96 GB | `apxinf` baseline `143.8 tok/s` / `megakernel-zoo` `149.5 tok/s` | **166.6 tok/s** (`6.001 ms/tok`), prefill **5,196 tok/s** (`2.6×` vs mkzoo) | **+15.9%** / **+11.4%** | Real OpenCode 7.3K–15.4K ctx (4 prompts × 512 tok), bit-identical | [inkling2.md](evidence/inkling2.md) |
| Inkling-2-Mini exact MTP sampling (`sample_gumbel_p1` + `sample_topkp_collect`) | M5 Ultra 96 GB | 1-token sync fallback `~78–81 tok/s` | **151.4–161.0 tok/s** @ 7.3K ctx (`T=0.7`, `top_p=0.95`) | **~2.0×** | 100% token-for-token exact vs 1-token reference | [inkling2.md](evidence/inkling2.md) |
| Inkling-2-Mini Dense Q8 decode (runtime Q8 + 3-way QKV) | M5 Ultra 96 GB | `megakernel-zoo` `149.5 tok/s` | **192.1 tok/s** (`5.205 ms/tok`), prefill **5,494 tok/s** | **+28.5%** | 54 ms load-time quant, OpenCode 7.3K–15.4K ctx | [inkling2.md](evidence/inkling2.md) |
| `d3-lite` GDN `fused_prep` (conv + SiLU + q/k/v split + norm) | M4 | MLX stock `3,278.4 ms` | **2,705.2 ms** | **-17.5%** | Measured in `apxinf` | [apxinf.md](evidence/apxinf.md) |
| `Qwen-Image` Metal 4 MPP BF16 GEMM (`mpp_bf16_gemm_nt`) | M4 | Quantized matmul | **1.09×** | **+9.0%** | Bit-exact parity | [apxinf.md](evidence/apxinf.md) |
| `Clef` GPU+ANE tile exchange (`ane_tile_handoff` / `merge`) | M1 Pro class | `ANEForge` `10.57 ms` | **9.30 ms** | **-12.0%** | System result (Core ML partitioning + tile exchange) | [ane.md](evidence/ane.md) |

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

See `evidence/inkling2.md`.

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
