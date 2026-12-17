# minicpm5_moe_all27_r8_routed_independent_shared_vs_direct paired receipt

compiled MetalInfer top-k, BF16 projections, shared routing and combine against same compiled MetalInfer operators with direct routing.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `27 independent layers, R=8, E=160, top_k=16, K=2048, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX

[Raw paired samples](minicpm5_moe_all27_r8_routed_independent_shared_vs_direct.json) · source SHA-256 `552efb7b4f6a51976d4a6625f0759bf5a4c1454b250149deade541d3402abdac`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 15135.03 | 14766.94 | 1220.99 | 14311.62 | 20427.40 |
| Baseline | 22285.49 | 21929.82 | 1536.05 | 20914.12 | 28749.04 |

Candidate wins `40/40` pairs. Median change `-32.66%`. Recommendation `candidate`.

MoE operators on synthetic BF16 rows. FP32 router, sigmoid selection with correction, normalized original scores times the configured scale and a BF16 shared expert. Both arms verified independently against MLX. Only the candidate builds a slot plan. Both arms include the full bank, router, expert projections, FP32 weighted reduction and shared branch. Excludes other model work.

The JSON includes the harness and checkpoint digests.
