# AGENTS.md — Guidelines for AI Coding Agents

This file defines the repository invariants, verification gates, and forbidden shortcuts for AI agents (Claude Code, Codex, Antigravity, Cursor, etc.) working on **MetalInfer**.

## Repository Map

- `kernels/gpu/*.metal`, `kernels/ane/*.metal`, `kernels/include/*.h` — **Single source of truth** for all MSL kernel bodies and headers (MLX `fast::metal_kernel` body format).
- `crates/metalinfer/` — Pure native Metal Rust host library (`Device`, `Launcher`, `KernelSpec`, `wrapper::build`, `specs`). Zero MLX dependency.
- `crates/metalinfer-bench/` — CLI for correctness gates (`gate <k>`), GPU-timestamp paired ABBA benchmarks (`bench <k>`), and steady-load power runs (`power-loop <k> <s>`).
- `python/metalinfer/` — Zero-build Python MLX drop-in package (`ops.py`, `device.py`, `_loader.py`, `bench.py`). Bundles `kernels/` into the wheel via `pyproject.toml`.
- `python/tests/test_ops.py` — End-to-end Python MLX parity tests.
- `tools/` — Measurement harnesses: `power.py` (whole-machine power sampler and integrator), `power_bench.py` (locked power-receipt orchestrator), `test_power.py` (hermetic math tests).
- `doc/measure.md` — Binding measurement contract for all benchmark and power claims.
- `evidence/` &amp; `evidence/receipts/` — Per-engine evidence inventory and raw paired ABBA and power receipts (`.json` + `.md`).

## Non-Negotiable Rules

1. **Never duplicate MSL**: Always read kernel bodies from `kernels/gpu/` and headers from `kernels/include/`. Do not inline copies in Rust or Python.
2. **Compile-verify every Metal change**: Any edit to `kernels/`, `wrapper.rs`, or `specs.rs` must pass `cargo test --workspace` (which compiles all Tier-1 shaders to real `MTLComputePipelineState` on CPU without heavy GPU load).
3. **Verify parity before benchmarking**: Run both Rust gates (`metalinfer-bench gate <k>`) and Python parity tests (`python3 -m unittest discover -s python/tests -v`) before reporting any speedup.
4. **Never benchmark under GPU contention**:
   - Check for active Metal/GPU workloads before timing.
   - Use `--lock /path/to/metal.lock` on shared machines.
   - If measured latency shows queue contention or abnormal floor inflation, **discard the run** — never commit contested receipts to `evidence/receipts/`.
5. **Never fabricate or extrapolate numbers**:
   - No cross-run speedup arithmetic.
   - No inferring baselines from ratios.
   - Never label engine-level `tok/s` as an isolated single-kernel speedup.
6. **Respect wrapper &amp; launcher contracts**:
   - `wrapper.rs` uses indexed `Binding::{InputData, InputShape, InputStrides, InputNdim, OutputData}(idx)` so strided metadata bindings (`<name>_strides`, `_shape`, `_ndim`) never shift buffer indices. Preserve this invariant.
   - Kernels using `atomic_fetch_add_explicit` / `atomic_store_explicit` must set `atomic_outputs = true` (and `init_value = Some(0.0)` when outputs require zero-initialization).
   - For standalone raw Metal compilation of MLX-derived kernels that reference `Limits<T>::finite_min`, include `kernels/include/limits.h` in the Rust `KernelSpec::header` (MLX already provides `Limits<T>` in its implicit preamble, so Python MLX wrappers omit `limits.h`).
7. **Keep the repository focused and legally clean**:
   - Do not add model graphs, tokenizers, or serving loops to MetalInfer.
   - Do not vendor large external engines without standalone paired wins.
   - Never copy closed-source code or constants; update `NOTICE` for any derived open-source kernel.

## Standard Verification Commands

```bash
# 1. Rust build, wrapper binding tests, Metal pipeline compile tests, smoke test
cargo test --workspace

# 2. Rust GPU correctness gates
cargo build --release -p metalinfer-bench
for g in packed_residual_rmsnorm causal_depthwise_conv moe_slot_plan_m4 \
         multirow_gemv_bf16 multirow_gemv_qkv3 sample_gumbel_gpu \
         sample_topkp_collect xattn_verify accept_len; do
  target/release/metalinfer-bench gate "$g"
done

# 3. Python MLX parity tests
PYTHONPATH=python python3 -m unittest discover -s python/tests -v

# 4. Python wheel packaging check (verifies kernels/ are bundled cleanly)
uv build --wheel --out-dir /tmp/metalinfer-wheel-check

# 5. Paired ABBA benchmark vs stock MLX (run only with exclusive GPU access)
PYTHONPATH=python python3 -m metalinfer.bench --op all --save-dir evidence/receipts

# 6. Power harness math (hermetic, no sampler, no GPU)
python3 tools/test_power.py

# 7. Power receipt for one kernel (run only with both metal locks free and no
#    foreign benchmark process; see doc/measure.md "Power receipts")
python3 tools/power_bench.py --kernel multirow_gemv_qkv3 --load-seconds 30
```
