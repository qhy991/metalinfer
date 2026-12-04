# sample_gumbel_vs_mlx paired receipt

metalinfer.sample_gumbel (zero-sync GPU SplitMix64 Gumbel-Max) against MLX stock (uniform + log-log Gumbel + argmax).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.4`
- Shape: `R=4, V=131072, T=0.7, F32`
- Boundary: Host wall time around mx.eval of 8 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: R=4, V=131072, T=0.7, deterministic exact GPU SplitMix64 Gumbel-Max

Raw samples: `evidence/receipts/sample_gumbel_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 56.76 | 38.14 | 41.27 | 32.46 | 231.11 |
| baseline (MLX stock) | 130.31 | 105.98 | 51.07 | 77.96 | 325.37 |

Candidate wins `39/40` paired blocks. Mean delta is `-56.44%`. Median delta is `-64.01%` (`2.78x`). Paired `t` is `8.73` on 39 degrees of freedom.
