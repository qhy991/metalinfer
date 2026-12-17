# minicpm5_moe_all27_r8_routed_correlated_direct paired receipt

compiled MetalInfer top-k, BF16 projections, direct routing and combine against compiled MLX stable sort, selected weights, BF16 gather_mm and FP32 sum.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `27 independent layers, R=8, E=160, top_k=16, K=2048, correlated`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX

[Raw paired samples](minicpm5_moe_all27_r8_routed_correlated_direct.json) · source SHA-256 `552efb7b4f6a51976d4a6625f0759bf5a4c1454b250149deade541d3402abdac`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 13681.07 | 13643.59 | 414.33 | 12860.08 | 14939.06 |
| Baseline | 13473.60 | 13451.86 | 419.15 | 12634.52 | 14908.50 |

Candidate wins `12/40` pairs. Median change `+1.43%`. Recommendation `inconclusive`.

MoE operators on synthetic BF16 rows. FP32 router, sigmoid selection with correction, normalized original scores times the configured scale and a BF16 shared expert. Both arms include the full bank, router, expert projections, FP32 weighted reduction and shared branch. Excludes other model work.

The JSON includes the harness and checkpoint digests.
