# qwen4_l0_r8_routed_independent_shared_vs_direct paired receipt

compiled MetalInfer top-k, block FP8 projections, shared routing and combine against same compiled MetalInfer operators with direct routing.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=8, E=256, top_k=8, K=2048, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX

[Raw paired samples](qwen4_l0_r8_routed_independent_shared_vs_direct.json) · source SHA-256 `552efb7b4f6a51976d4a6625f0759bf5a4c1454b250149deade541d3402abdac`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 174.77 | 174.25 | 7.34 | 162.41 | 189.51 |
| Baseline | 172.71 | 172.42 | 5.47 | 164.67 | 184.69 |

Candidate wins `17/40` pairs. Median change `+1.06%`. Recommendation `inconclusive`.

MoE operators on synthetic BF16 rows. Selected softmax, gated shared expert and E4M3 weights expanded before timing in MLX. Both arms verified independently against MLX. Only the candidate builds a slot plan. Both arms include the full bank, router, expert projections, FP32 weighted reduction and shared branch. Excludes other model work.

The JSON includes the harness and checkpoint digests.
