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
tools/                      extraction scripts
```

## Claims

Every performance claim in this repo names the device, the shape, and the
baseline. A claim without a paired sample is not a claim. Cross run speedup
arithmetic is out. See `doc/measure.md` for the contract.

Do not compare these kernels against Accelerate, the AMX, or llama.cpp unless
the comparison is same condition. No measurement of that kind exists in this
repo today.

## License

Apache-2.0 with MIT derived sections. `NOTICE` lists every upstream and the
revisions they come from. Carry `NOTICE` with any copy.
