# prefill_residual_rms_vs_mlx paired receipt

metalinfer.prefill_residual_rms (single fused residual add + RMSNorm) against MLX stock (h + a + mx.fast.rms_norm).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `R=512, D=2048, F32`
- Boundary: Host wall time around mx.eval of 32 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 512x2048 F32, res max_abs=0.000000, nrm max_abs=0.000000

Raw samples: `evidence/receipts/prefill_residual_rms_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 23.02 | 18.36 | 21.04 | 17.46 | 151.89 |
| baseline (MLX stock) | 19.80 | 19.14 | 1.71 | 17.30 | 25.00 |

Candidate wins `21/40` paired blocks. Mean delta is `+16.31%`. Median delta is `-4.08%` (`1.04x`). Paired `t` is `-1.02` on 39 degrees of freedom.
