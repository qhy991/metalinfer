# MiniMax-H3 kernels

Two kernel groups in the EngineTailor MiniMax-H3 native engine: the d3lite
native set and the vendored h3.c shader library.

## d3lite native

Five standalone `.metal` files. They came from the same apxinf sources as
the GPU lane kernels in this repo. The apxinf copies are authoritative. This
engine's copies differ only in provenance headers.

| File | Purpose |
| --- | --- |
| `gdn_fused_prep.metal` | Graft's fused prep: causal conv + SiLU + q/k/v split + qk norm |
| `gated_delta_four_values.metal` | Gated-DeltaNet recurrence, 4 rows per simdgroup |
| `gated_delta_eight_lanes.metal` | Gated-DeltaNet recurrence, 8 rows per simdgroup |
| `causal_depthwise_conv.metal` | Causal depthwise conv, zero history |
| `rope_half_split.metal` | Half-split partial rotary embedding |

Promoted point for the d3lite executor:
`gdn_core=apxinf_eight_lanes, conv1d=apxinf, rope=apxinf, gemm_dtype=f16,
compile=model, gdn_block=fused_prep`.

Acceptance evidence for this set lives in `evidence/apxinf.md`. The
strongest result is the d3-lite native `fused_prep` arm at 2705.2 ms against
the MLX stock 3278.4 ms, a 17.5% reduction on M4.

## qwen3_tts

**qk_norm_rope_stock** (`tts_predictor_qk_norm_rope_stock`). BF16 q/k
RMSNorm plus RoPE for one decode row, at the stock path's rounding
boundaries. Graft 2026-10-21. The kernel keeps all five BF16 roundings of
the mlx-audio `q_norm` / `k_norm` / `apply_rotary_pos_emb` path. Source:
`kernels/gpu/qk_norm_rope_stock.metal`.

This kernel is unqualified. It is built by the engine but never enabled on
the measured path. Do not cite it as a win.

**tts_predictor_bf16_swiglu**. MSL SwiGLU preserving the FP32 SiLU and BF16
multiply seam. Inline source in the engine's `kernels.py:143`. Extracted to
`kernels/gpu/tts_swiglu.metal`. Also unqualified and never enabled.

## h3.c

The full antirez/h3.c shader library and its Objective-C host. 4333 lines
of MSL, roughly 100 entry points. Pure Metal, no MLX. Vendored at
`kernels/vendor/h3c/`. Provenance and the D1 deviation are in that
directory's `README.md`.

The lane's registered gate passed with D1. Lane runs match the frozen
capture on 100 of 100 frames plus audio. Seed-43 negative control passed.
Paired cell drift is at most 0.14 percent. Source:
`enginetailor-minimax-h3-native/runs/minimax-h3-native-engine/RESULT.md:31-47`.

The v2 workload's baseline capture was absent when this was recorded, so
v2 per-cell medians and v2 A/A noise were not measured. The gate evidence
above is for the v1 cells.

## What this evidence is not

No throughput measurement against MLX exists for the d3lite native set in
this engine. The apxinf measurements for the same kernels are the win.
The h3.c gate is a quality gate, not a speedup. It proves the lane is
faithful to the reference, not that it beats another stack.
