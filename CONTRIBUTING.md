# Contributing to MetalInfer

MetalInfer aims to be the **FlashInfer / CUTLASS for Apple Silicon** — a standalone, high-trust library of Metal (GPU) and ANE handoff kernels usable from both **Python / MLX** and **Rust / native Metal**.

To keep the library sharp, credible, and easy to adopt, every contribution follows five core principles.

---

## Core Principles

### 1. Single Source of Truth for Shaders
- Every MSL kernel body lives **once** under `kernels/gpu/` or `kernels/ane/`, with shared headers in `kernels/include/`.
- Both `crates/metalinfer` (Rust native Metal) and `python/metalinfer` (Python MLX) read from `kernels/` directly. Never duplicate `.metal` source strings in Rust or Python files.
- Keep model graphs, KV-cache schedulers, tokenizers, and speculative state machines out of this repository — they belong in the calling inference engine.

### 2. Correctness Before Timing
- Every kernel must pass an independent correctness gate **before** any performance number is recorded:
  - Rust gate in `crates/metalinfer-bench/src/main.rs` (`metalinfer-bench gate <kernel>`) and compile check in `crates/metalinfer/tests/`.
  - Python parity test in `python/tests/test_ops.py` against a stock MLX or host reference.
- Bit-exact reductions should include `#pragma clang fp contract(off)` when matching reference rounding is part of the contract.

### 3. Paired Receipts, Zero Cross-Run Arithmetic
- Follow [doc/measure.md](doc/measure.md) strictly:
  - Run candidate and baseline inside the **same process**, alternating **AB / BA** blocks (default 40 blocks) under an exclusive GPU lock (`--lock` on shared machines).
  - Save raw per-block samples in `evidence/receipts/<name>.json` plus a concise statistical summary in `evidence/receipts/<name>.md` (mean, median, stdev, min, max, paired win count, paired `t`, order-effect check).
  - Never compare numbers collected in separate runs or separate sessions.
  - Clearly separate **isolated kernel receipts** from **engine-level / system-level** results.
  - Never report numbers measured under GPU contention.

### 4. Architecture-Gated &amp; Safe Fallback
- Apple Silicon GPU generations (`applegpu_g14*`, `g15*`, `g16*`, `g17*`) differ materially in register pressure, SIMD throughput, and Metal 4 MPP / NAX support.
- Always record the exact `architecture` string (e.g. `applegpu_g17d`) in receipts and qualify enablement via `qualified_architectures` / `metalinfer.is_qualified(...)`.
- Python MLX wrappers should accept `auto_fallback: bool = True` and fall back cleanly to stock MLX ops for unsupported shapes, dtypes, or architectures so downstream users can adopt kernels with zero risk.

### 5. Clean Provenance &amp; Licensing
- Only contribute original kernels or derivations from permissive open-source licenses (Apache-2.0, MIT, BSD-3-Clause).
- Record every upstream source, copyright notice, and git revision in `NOTICE`.
- Never copy code or constants from closed-source engines, and do not vendor multi-thousand-line third-party runtimes without a verified standalone win.

---

## Adding a New Kernel (Checklist)

1. **Add MSL source**: Place the kernel body in `kernels/gpu/<name>.metal` (and any shared header in `kernels/include/`). Follow the `mx.fast.metal_kernel` body convention so both `crates/metalinfer` and `python/metalinfer` compile it unchanged.
2. **Add Rust spec &amp; compile test**:
   - Add a builder in `crates/metalinfer/src/specs.rs`.
   - Add a pipeline compile test in `crates/metalinfer/tests/` (`Launcher::compile` verifies MSL syntax, templates, and bindings with zero GPU dispatch).
   - Add a correctness gate (and optional paired ABBA bench) in `crates/metalinfer-bench/src/main.rs`.
3. **Add Python MLX wrapper &amp; parity test**:
   - Expose a clean drop-in `mx.array` function in `python/metalinfer/ops.py` and re-export it in `python/metalinfer/__init__.py`.
   - Add a parity test in `python/tests/test_ops.py`.
   - Add a paired vs-MLX benchmark in `python/metalinfer/bench.py`.
4. **Verify &amp; record evidence**:
   ```bash
   cargo test --workspace
   cargo run --release -p metalinfer-bench -- gate <kernel>
   PYTHONPATH=python python3 -m unittest discover -s python/tests -v
   PYTHONPATH=python python3 -m metalinfer.bench --op <kernel> --save-dir evidence/receipts
   ```
5. **Update docs**: Document the kernel contract in `kernels/gpu/README.md`, add attribution to `NOTICE`, and link the receipt in `evidence/` and `README.md`.
