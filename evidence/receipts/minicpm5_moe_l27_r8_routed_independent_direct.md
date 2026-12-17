# minicpm5_moe_l27_r8_routed_independent_direct paired receipt

compiled MetalInfer top-k, BF16 projections, direct routing and combine against compiled MLX stable sort, selected weights, BF16 gather_mm and FP32 sum.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=8, E=160, top_k=16, K=2048, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX

[Raw paired samples](minicpm5_moe_l27_r8_routed_independent_direct.json) · source SHA-256 `a236b3870c9e17c3e1987ca849bf167ce401db037b6be1be5d1ca2855d8ed2f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 723.10 | 715.79 | 70.88 | 610.20 | 905.21 |
| Baseline | 699.47 | 700.07 | 61.60 | 581.47 | 859.05 |

Candidate wins `14/40` pairs. Median change `+2.24%`. Recommendation `inconclusive`.

MoE operators on synthetic BF16 rows. FP32 router, sigmoid selection with correction, normalized original scores times the configured scale and a BF16 shared expert. Both arms include the full bank, router, expert projections, FP32 weighted reduction and shared branch. Excludes other model work.

The JSON includes the harness and checkpoint digests.
