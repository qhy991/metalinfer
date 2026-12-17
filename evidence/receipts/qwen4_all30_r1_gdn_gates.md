# qwen4_all30_r1_gdn_gates paired receipt

compiled MetalInfer gdn_gates against compiled MLX A/B projections and MetalInfer GDN decode.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=1, input width=2048, BF16, GDN decode with inline versus separate A/B projections, QKV and Z precomputed, excluding the final output projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r1_gdn_gates.json) · source SHA-256 `84cd43f23ed6fe9aea528dd44a895ceca56f93211a5c79e6d1be55d117218c19`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 392.43 | 388.33 | 10.99 | 377.98 | 418.56 |
| Baseline | 508.20 | 502.13 | 23.05 | 475.94 | 593.69 |

Candidate wins `40/40` pairs. Median change `-22.66%`. Recommendation `candidate`.

One sweep of GDN decode with inline versus separate A/B projections, QKV and Z precomputed, excluding the final output projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
