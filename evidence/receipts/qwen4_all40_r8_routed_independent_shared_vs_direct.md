# qwen4_all40_r8_routed_independent_shared_vs_direct paired receipt

compiled MetalInfer top-k, block FP8 projections, shared routing and combine against same compiled MetalInfer operators with direct routing.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=8, E=256, top_k=8, K=2048, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX

[Raw paired samples](qwen4_all40_r8_routed_independent_shared_vs_direct.json) · source SHA-256 `802305f0d186948031cc71182172967ef81b8d89db12386dc1ac2474c5d7e040`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 7206.04 | 7186.21 | 71.14 | 7096.79 | 7380.04 |
| Baseline | 7569.89 | 7565.66 | 77.67 | 7430.73 | 7814.85 |

Candidate wins `40/40` pairs. Median change `-5.02%`. Recommendation `candidate`.

MoE operators on synthetic BF16 rows. Both timed paths keep the complete E4M3 banks. Only the untimed MLX check expands the selected matrices to BF16 in route order, one layer at a time. Both arms verified independently against MLX. Only the candidate builds a slot plan. Both arms include the full bank, router, expert projections, FP32 weighted reduction and shared branch. Excludes other model work.

The JSON includes the harness and checkpoint digests.
