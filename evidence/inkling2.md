# inkling2 kernels

Three custom kernels in the EngineTailor inkling2 native engine. They ran
inside the engine that carried the oMLX 0.8.2 lane. This file records where
each kernel came from and what accepted it.

## Kernels

**attn_res** (`omlx_inkling2_attn_res_{blocks}_{queries}`). Fused depth
mixing. One threadgroup per token row. It dots every source with every query,
softmaxes over sources, and takes the weighted sum without stacking the
sources. The source is generated per `(blocks, queries)` as a Python
f-string. The generator is `enginetailor/models/inkling2/vendor/kernels.py:19`.
The generated body is not stored as a static file. It is a function of
`blocks` and `queries` at runtime.

**flash_banded** (`omlx_inkling2_flash_banded`). BF16 prefill flash
attention. 32 query by 16 key tiles, four simdgroups, log2 online softmax,
simdgroup 8x8 MMA. Handles a relative bias band, per-query sinks, a sliding
window, and left padding. Source extracted to `kernels/gpu/flash_source.metal`
from `kernels.py:148`. Launch site `kernels.py:335`.

**route_topk** (`omlx_inkling2_route_topk`). Fused sigmoid, top-k by
score plus bias, and renormalized unbiased weights. SIMD prefix-min
selection. Source extracted to `kernels/gpu/router_source.metal` from
`kernels.py:467`. Launch site `kernels.py:512`. Gated on GPU and `E`
multiple of 32. CPU and odd `E` take the Python fallback.

## Acceptance

The gate is a quality gate, not a throughput comparison. The engine's
registered gate is teacher-forced top-1 agreement against a frozen oracle
over 384 positions.

| run | result |
| --- | --- |
| GATE (teacher-forced) | PASS 99.740% (383/384); one miss, p4096 pos 77, rank 1, gap 0.048 |
| negative control | CONTROL PASS, corrupted 49.740% (191/384) |
| semantic review | 7/7, both controls convicted |

Measured on the unmodified baseline, oMLX original arm, MTP on, M5 Ultra
96 GB. Source: `enginetailor-inkling2-native/docs/CALIBRATION.md:61-70` and
`campaigns/inkling2-mini-m5ultra-bringup/OBJECTIVE.md:67-68`.

## What this evidence is not

No throughput measurement against MLX exists for these three kernels. The
gate proves the kernels are faithful to the model. It does not prove they are
faster than anything. Do not cite this file as a speedup.

The gate is also the unmodified baseline's gate. It measures the quality of
the lane these kernels belong to, not the kernels in isolation.

---

## Tier-1 Decode, Verify, and Speculative Sampling Kernels (ApxInf PR #270 & #271)

Extracted from ApxInf PR `#270` (`a4a60e53`) and PR `#271` (`627cf094`) via
`tools/extract_apxinf_inkling2.py`. All 16 kernel bodies and 3 shared headers
(`kernels/include/{moe_slot_m4_lut,gumbel_splitmix64,limits}.h`) compile to
native `MTLComputePipelineState` pipelines through `crates/metal-kernels`
without MLX (`crates/metal-kernels/tests/inkling2_compile.rs`).

### Kernel Groups

1. **M=4 Shared-Weight MoE Deduplication (`moe_slot_plan_m4`, `moe_slot_m4_qmv`, `moe_slot_m4_qmv_swiglu`)**
   - Packs routing pairs sharing the same expert into 1..4-pair slots and loads
     each quantized expert tile once per slot using 256-entry FP4 E2M1 / FP8
     E4M3 constant LUTs and `uint32`/`vec4` loads.
2. **Multi-Row Exact GEMV & Certified Q8 Screen (`multirow_gemv_bf16`, `multirow_gemv_qkv3`, `q8_screen_lm_head`, `q8_screen_select`)**
   - Decode-bit-exact `M=1..16` BF16 GEMV, 3-way routed sliding `in_proj`
     (`qkv3`), and certified Q8 g64 LM-head screen with `TM=1` register-spill
     protection for `R > 4`.
3. **Split-KV Banded / Sliding-Window Verify Attention (`xattn_pass1_rows`, `xattn_pass2`)**
   - Multi-row (`R=1..16`) strided verify attention with relative bias band,
     per-query sinks, and sliding window (eliminates contiguous input copies).
4. **Deterministic GPU Gumbel-Max Speculative Sampling (`sample_gumbel_p1`, `argmax_p2`, `sample_topkp_stats`, `sample_topkp_collect`, `markov_sample_p1`, `markov_sample_p2`, `accept_len`)**
   - SplitMix64 Gumbel-Max kernels + 2-pass GPU sparse nucleus compaction
     (`atomic_outputs` + `init_value=0.0`), matching host 1-token reference
     sampling token-for-token.

### Current Evidence Status (Per `doc/measure.md`)

- **Pipeline compilation (verified locally, zero GPU dispatches)**: all 16
  kernels compile cleanly to `MTLComputePipelineState` via
  `cargo test --test inkling2_compile`.
- **Engine-level reference (NOT a per-kernel receipt)**: measured in `apxinf`
  on Apple M5 Ultra 96 GB over 4 real OpenCode prompts (7.3K–15.4K ctx, 512 gen
  tokens):
  - Lossless BF16 decode (`#270`): `166.6 tok/s` (`6.001 ms/tok`, +15.9% vs
    `apxinf` baseline `143.8 tok/s`, +11.4% vs `megakernel-zoo` `149.5 tok/s`).
  - Dense Q8 decode (`#271`): `192.1 tok/s` (`5.205 ms/tok`, +28.5% vs
    `megakernel-zoo`).
  - Exact Gumbel-Max MTP sampling (`#271`, 7.3K ctx): `151.4–161.0 tok/s`
    (~2x vs ~80 tok/s 1-token sync fallback), 100% token-for-token exact match
    on `T=0.7`, `T=0.7 + top_p=0.95`, and `T=1.0 + top_k=40 + top_p=0.95`.
- **Per-kernel gates & paired ABBA receipts (verified on `applegpu_g17d`)**:
  - All 7 registered correctness gates pass on `applegpu_g17d` (`metal-kernels-bench gate <name>`):
    - `moe_slot_plan_m4`: `E=64 NP=32 slots=25`, bit exact
    - `multirow_gemv_bf16`: `4x256->128`, `max_abs=0.003880`
    - `multirow_gemv_qkv3`: `4x256->256`, `max_abs=0.003865`
    - `sample_gumbel_gpu`: `4x8192`, exact token match vs host SplitMix64
    - `sample_topkp_collect`: `3x4096`, exact sparse nucleus match (`atomic_outputs` + `init_value=0`)
    - `xattn_verify`: `hq=4 rows=4 seq=52 win=32`, `max_abs=0.000121`
    - `accept_len`: `K=7 prefix=3`, exact
  - First paired ABBA receipt: `evidence/receipts/multirow_gemv_qkv3.md`
    (`evidence/receipts/multirow_gemv_qkv3.json`) — `4x6144` bit exact,
    `42.83 us` mean (`33.29 us` median) vs `69.18 us` (`61.52 us` median),
    `-38.09%` mean / `-45.89%` median, `38/40` paired wins (`t=6.20`) on
    `applegpu_g17d` (same-engine 1 launch vs 3 launches).
  - Additional per-kernel paired receipts against MLX stock ops (e.g.,
    `moe_slot_m4_qmv` vs MLX `gather_qmm`, `sample_gumbel_gpu` vs MLX
    categorical) remain pending. Per `doc/measure.md`, do not cite the
    engine-level numbers above as isolated per-kernel speedups.
