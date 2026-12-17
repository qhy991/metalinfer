# qwen4_all40_r8_routed_independent_shared_vector_vs_direct paired receipt

compiled MetalInfer top-k, vectorized block FP8 projections, shared routing and combine against same compiled MetalInfer operators with direct routing and scalar E4M3 decoding.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=8, E=256, top_k=8, K=2048, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX

[Raw paired samples](qwen4_all40_r8_routed_independent_shared_vector_vs_direct.json) · source SHA-256 `8b742bde4724d138ffd22b0a0fc25b20c4d15b5b12104192835c5223cebcd792`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 7067.16 | 7063.28 | 67.27 | 6967.17 | 7256.02 |
| Baseline | 7533.32 | 7531.30 | 66.81 | 7368.98 | 7721.83 |

Candidate wins `40/40` pairs. Median change `-6.21%`. Recommendation `candidate`.

MoE operators on synthetic BF16 rows. Both timed paths keep the complete E4M3 banks. Only the untimed MLX check expands the selected matrices to BF16 in route order, one layer at a time. Both arms verified independently against MLX. The candidate decodes four adjacent E4M3 codes together. Only the candidate builds a slot plan. Both arms include the full bank, router, expert projections, FP32 weighted reduction and shared branch. Excludes other model work.

The JSON includes the harness and checkpoint digests.
