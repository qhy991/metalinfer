# sample_topkp_vs_mlx paired receipt

metalinfer.sample_topkp (2-pass GPU sparse compaction + exact SplitMix64 Gumbel-Max) against MLX stock (full-vocab argsort + softmax + cumsum + categorical).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.4`
- Shape: `R=4, V=131072, T=0.7, top_p=0.95, F32`
- Boundary: End-to-end sampling wall time per call returning host token IDs (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: R=4, V=131072, T=0.7, top_p=0.95, deterministic exact sparse nucleus

Raw samples: `evidence/receipts/sample_topkp_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 400.11 | 396.63 | 20.03 | 365.88 | 462.96 |
| baseline (MLX stock) | 477.47 | 472.87 | 21.43 | 448.46 | 553.67 |

Candidate wins `40/40` paired blocks. Mean delta is `-16.20%`. Median delta is `-16.12%` (`1.19x`). Paired `t` is `18.96` on 39 degrees of freedom.
