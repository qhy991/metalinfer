# l2_clip_fused_vs_mlx paired receipt

metalinfer.l2_clip_fused (single SIMD-group Metal launch) against MLX stock (scale + L2 norm + clip + tau multiply).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `B=1, L=512, H=32, D=128, F32 (full scale + tau)`
- Boundary: Host wall time around mx.eval of 24 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 1x512x32x128 F32, max_abs=0.000000

Raw samples: `evidence/receipts/l2_clip_fused_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 25.66 | 19.64 | 20.38 | 18.70 | 130.99 |
| baseline (MLX stock) | 80.63 | 70.98 | 39.54 | 69.78 | 315.14 |

Candidate wins `40/40` paired blocks. Mean delta is `-68.18%`. Median delta is `-72.32%` (`3.61x`). Paired `t` is `14.61` on 39 degrees of freedom.
