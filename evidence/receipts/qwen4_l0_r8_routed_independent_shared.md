# qwen4_l0_r8_routed_independent_shared paired receipt

compiled MetalInfer top-k, block FP8 projections, shared routing and combine against compiled MLX stable sort, selected weights, BF16 gather_mm and FP32 sum.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=8, E=256, top_k=8, K=2048, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX

[Raw paired samples](qwen4_l0_r8_routed_independent_shared.json) · source SHA-256 `a236b3870c9e17c3e1987ca849bf167ce401db037b6be1be5d1ca2855d8ed2f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 186.02 | 184.98 | 11.83 | 162.86 | 223.54 |
| Baseline | 288.37 | 286.93 | 6.48 | 272.52 | 305.76 |

Candidate wins `40/40` pairs. Median change `-35.53%`. Recommendation `candidate`.

MoE operators on synthetic BF16 rows. Selected softmax, gated shared expert and E4M3 weights expanded before timing in MLX. Both arms include the full bank, router, expert projections, FP32 weighted reduction and shared branch. Excludes other model work.

The JSON includes the harness and checkpoint digests.
