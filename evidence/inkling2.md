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
`tools/extract_apxinf_inkling2.py`. Both PRs are OPEN and unmerged; their
heads are unchanged since extraction, and no newer Metal GPU kernel work
exists on `infinigence/ApxInf` main or in any later PR. The extraction
covers the MoE slot_m4, multirow GEMV/QKV, Q8 screen, banded verify
attention, and speculative sampling families. It does not cover every
Metal kernel the apxinf engine dispatches. See `kernels/gpu/README.md` for
the per-kernel inventory and each file's extraction status.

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
  `cargo test --test gpu_contracts`.
- **Engine-level reference (NOT a per-kernel receipt)**: measured in `apxinf`
  on Apple M5 Ultra 96 GB over 4 real OpenCode prompts (7.3K–15.4K ctx, 512 gen
  tokens), same-condition run against `apxinf` baseline and `megakernel-zoo`
  default (`NGRAM=1`). Per-prompt decode:

  | prompt | baseline | mkzoo | #270 BF16 | #271 Q8 | #271 Q4 |
  | --- | --- | --- | --- | --- | --- |
  | opencode-edit-5k (7.3K) | 149.6 | 150.2 | 172.0 | 190.2 | 192.5 |
  | agent-pi-9k (9.4K) | 141.7 | 126.6 | 149.4 | 223.1 | 173.2 |
  | agent-cc-14k (14.0K) | 160.6 | 206.8 | 211.5 | 198.8 | 237.4 |
  | opencode-code-16k (15.4K) | 127.5 | 136.0 | 147.7 | 165.2 | 159.2 |

  All values are `tok/s`. 4-prompt means:

  | arm | decode | prefill |
  | --- | --- | --- |
  | `apxinf` baseline | 143.8 tok/s (6.953 ms/tok) | 4,552 tok/s |
  | `megakernel-zoo` default | 149.5 tok/s (6.687 ms/tok) | 1,996 tok/s |
  | `#270` BF16 lossless | 166.6 tok/s (6.001 ms/tok, +11.4% vs mkzoo) | 5,196 tok/s (2.6x vs mkzoo) |
  | `#271` Dense Q8 | 192.1 tok/s (5.205 ms/tok, +28.5% vs mkzoo) | 5,494 tok/s (2.75x vs mkzoo) |
  | `#271` Dense Q4 | 186.4 tok/s (5.366 ms/tok, +24.7% vs mkzoo) | 5,536 tok/s (2.77x vs mkzoo) |

  Non-greedy sampling at 7.3K ctx (`T=0.7` / `T=0.7, p=0.95`): baseline,
  mkzoo and `#270` fall back to `~78–81 tok/s` (1-token sync). `#271` exact
  Gumbel-Max MTP sampling reaches `151.4` and `159.1–161.0 tok/s` with 100%
  token-for-token parity across `T=0.7`, `T=0.7 + top_p=0.95`, and
  `T=1.0 + top_k=40 + top_p=0.95`. BF16 is bit-exact at `0 ms` load cost.
  Runtime Q8/Q4 quantization adds `+54 ms` at load. mkzoo does not support
  sampling MTP.
- **Per-kernel gates & paired ABBA receipts (verified on `applegpu_g17d`)**:
  - All 7 registered correctness gates pass on `applegpu_g17d` (`metalinfer-bench gate <name>`):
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

### Known Extraction Gaps

An inventory of `MetalKernel::new` call sites in the apxinf PR `#271` head
shows kernel families that this repo has not yet extracted. These are real
dispatches in the engine, not dead code. The engine-level results above
exercise them.

Closed on 2026-12-04 (extracted, specs, and compile-verified):

- `wide_gemv`: `WIDE_GEMV_SOURCE`, byte identical.
- `moe_combine_sorted`, `moe_combine_rows`: `MOE_COMBINE_*_SOURCE`, byte identical.
- `screen_lstar`, `gather_gemv`, `screen_final`: the three missing
  `screen_argmax` arms. `gather_gemv` and `screen_final` are `.replace` and
  `format!` assemblies; the extractor reproduces apxinf's construction.
- `prefill_residual_rms`, `prefill_residual_out`: byte identical.
- General lane: `f16_gate_swiglu`, `f16_gemm_bf16`,
  `f16_gemm_bf16_high`, `f16_gemm_bf16_steel`, `f16_gemm_bf16_wn2`,
  `f16_gemm_bf16_wn2_copy_low`, `q4_row_decode_f16`, `pad_rows_f16`,
  `interleaved_qk_norm_rope`, `swiglu_down_m1_packed`,
  `swiglu_gate_up_m2`, `mpp_f16_gemm_bf16`,
  `mpp_f16_gemm_bf16_copy_low`, `q4_transpose_decode_bf16`,
  `q4_transpose_decode_f16`, plus `steel_gate_swiglu.h`. All byte identical
  to apxinf `native/`.

- `markov_argmax_p1`, `markov_argmax_p2`: verbatim `SRC` consts inside
  `markov_argmax_prob`.
- `loopmix_gemv_t`: verbatim `LOOPMIX_GEMV_T_SOURCE`.
- `loopmix_down`, `loopmix_down_perm`, `loopmix_gates`: `format!` assemblies
  over `LOOPMIX_PAIR_HEAD`, the `loopmix_acc_slice` of gemv_t,
  `LOOPMIX_PAIR_SWAP`, and `LOOPMIX_ACC_PERM`, matching apxinf's construction.
- `conv_window`, `prefill_static_conv`: verbatim `CONV_WINDOW_SOURCE` and
  `PREFILL_STATIC_CONV_SOURCE`, strided, no-FMA header.
- `gather_qmv_tile`, `prefill_moe_swiglu_v4`, `moe_swiglu_scaled`: verbatim
  `TILE_QMV_SOURCE`, `PREFILL_MOE_SWIGLU_V4_SOURCE`, `MOE_SWIGLU_SOURCE`.
- `multirow_gemv_router16`: `MULTIROW_GEMV_SOURCE` with `matp` forced to
  `bfloat`, `TM = 1`.
- `gather_qmv_tile_swiglu`: `TILE_QMV_SOURCE` with the final store replaced by
  the softcapped SwiGLU epilogue, same `.replace` pair as apxinf.
- `nax_full_attention`: `NAX_KERNEL_FN` (namespace) + `NAX_BODY`. The
  MLX 0.32.4 `steel/attn/nax.h` and `steel/utils.h` headers are inlined into
  `kernels/include/steel_attn_nax.h`. Header-only, no `.metal` file.
- `loop_glue` prefill/decode fusion set: `conv_fused` (`CONVF_SOURCE`, three
  `mode` arms), `prefill_dynamic_conv`, `prefill_mix_head`,
  `prefill_mix_head_opt`, `prefill_mix_tail`, `prefill_mix_tail_rms`,
  `prefill_gate_out` (all verbatim consts), plus `l2_clip_fused`
  (`L2_CLIP_SOURCE`) and `rms_fused` (`RMS_SOURCE`).
- Attention extras: `xattn_xr_probe` (`XATTN_XR_PROBE`),
  `xattn_pass2_gate` (`xattn_pass2` with the sigmoid-gate store replacement),
  `attn_res` (`build_attn_res_source(blocks, regs)` format! assembly, `p` +
  `b0..b{n-1}` inputs, two-phase softmax).

All compile-verified in
`tests/gpu_contracts.rs::loop_glue_and_attn_kernels_compile`. Workload dimensions
for every spec call come from `metalinfer::shapes`.
This closes every verbatim and single-template `MetalKernel::new` call site in
the apxinf #271 head. Remaining work is `MetalKernel::new_strided` call sites
and multi-template `format!` generators (dynamic grid/K/epilogue combinations
per layer), which are parameterized by the specs above rather than extracted as
fixed sources.

### Additional isolated vs-MLX paired AB/BA receipts (`applegpu_g17d`, 2026-12-05)

40-block alternating AB/BA runs under exclusive GPU locks, parity-checked before
timing, MLX `0.32.5` on Apple M5 Ultra (`applegpu_g17d`):

| Kernel | Shape | MetalInfer median | MLX stock median | Median Δ (Speedup) | Paired wins | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `attn_res` | `R=256, NS=3, Q=2, H=2048, F32` | `15.62 us` | `88.87 us` | `-82.42%` (`5.69×`) | `40/40` (`t=30.11`) | `evidence/receipts/attn_res_vs_mlx.md` |
| `l2_clip_fused` | `B=1, L=512, H=32, D=128, F32` | `19.64 us` | `70.98 us` | `-72.32%` (`3.61×`) | `40/40` (`t=14.61`) | `evidence/receipts/l2_clip_fused_vs_mlx.md` |
| `moe_swiglu_scaled` | `P=256, I=768, E=64, BF16` | `11.39 us` | `39.82 us` | `-71.39%` (`3.50×`) | `40/40` (`t=68.72`) | `evidence/receipts/moe_swiglu_scaled_vs_mlx.md` |
| `prefill_residual_rms` | `R=512, D=2048, F32` | `18.36 us` | `19.14 us` | `-4.08%` (`1.04×`) | `21/40` (near-parity) | `evidence/receipts/prefill_residual_rms_vs_mlx.md` |

### Whole-machine power receipts (`metalinfer-power.v1`, `Mac17,15`, 2026-12-05)

Exclusive dual-lock runs (`10 s` idle before / `20 s` batched load / `10 s` idle
after, `100 ms` `ane-powermetrics`, 100% coverage on all three windows, all four
validity gates passed). Per `doc/measure.md`, read per-call energy alongside
call latency and compare power numbers only on the same machine:

| Kernel | Calls (20 s) | Call time | Idle GPU | Load GPU | GPU energy / call | CPU energy / call | GPU EDP (J·s) | Receipt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `xattn_verify` (`ctx=4096, R=4, Hq=32`) | `188,032` | `106.4 us` | `13.6 mW` | `56.25 W` | `5.994 mJ` | `0.146 mJ` | `6.38e-07` | `evidence/receipts/xattn_verify-power.json` |
| `multirow_gemv_qkv3` (`R=4, 2048→6144`) | `1,161,792` | `17.2 us` | `8.3 mW` | `52.33 W` | `0.903 mJ` | `0.026 mJ` | `1.55e-08` | `evidence/receipts/multirow_gemv_qkv3-power.json` |
| `sample_gumbel_gpu` (`R=4, V=131072`) | `1,077,760` | `18.6 us` | `4.7 mW` | `22.54 W` | `0.419 mJ` | `0.060 mJ` | `7.77e-09` | `evidence/receipts/sample_gumbel_gpu-power.json` |
