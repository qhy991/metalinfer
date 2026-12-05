# gdn_fused_prep_vs_mlx paired receipt

metalinfer.gdn_fused_prep (single fused Metal launch) against MLX stock (mx.pad + mx.conv1d + SiLU + split + per-head L2 norm).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `T=512, Hk=16, Hv=16, Dk=128, Dv=128, S=4, C=6144, BF16`
- Boundary: Host wall time around mx.eval of 16 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: T=512 C=6144 BF16, max_abs=(q=0.000122, k=0.000488, v=0.000488)

Raw samples: `evidence/receipts/gdn_fused_prep_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 35.71 | 32.10 | 19.25 | 31.03 | 153.47 |
| baseline (MLX stock) | 220.16 | 193.85 | 141.28 | 190.25 | 1081.73 |

Candidate wins `40/40` paired blocks. Mean delta is `-83.78%`. Median delta is `-83.44%` (`6.04x`). Paired `t` is `9.56` on 39 degrees of freedom.
