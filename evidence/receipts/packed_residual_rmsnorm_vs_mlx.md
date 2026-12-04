# packed_residual_rmsnorm_vs_mlx paired receipt

metalinfer.packed_residual_rmsnorm (1 fused Metal launch) against MLX stock (x + delta; mx.fast.rms_norm).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.4`
- Shape: `width=2048, BF16`
- Boundary: Host wall time around mx.eval of 32 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: residual bit-exact, norm max_abs=0.000000

Raw samples: `evidence/receipts/packed_residual_rmsnorm_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 17.04 | 11.77 | 7.23 | 10.65 | 31.02 |
| baseline (MLX stock) | 14.66 | 8.51 | 8.88 | 7.58 | 29.44 |

Candidate wins `11/40` paired blocks. Mean delta is `+16.21%`. Median delta is `+38.37%` (`0.72x`). Paired `t` is `-2.43` on 39 degrees of freedom.
