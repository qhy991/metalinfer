# layer_norm_modulate_4096_vs_mlx paired receipt

metalinfer.layer_norm_modulate_4096 (single fused LayerNorm + AdaLN launch) against MLX stock (mx.fast.layer_norm + (1 + mod) multiply).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `B=1, T=1024, D=4096, BF16`
- Boundary: Host wall time around mx.eval of 24 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 1x1024x4096 BF16, max_abs=0.007812

Raw samples: `evidence/receipts/layer_norm_modulate_4096_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 25.89 | 19.04 | 17.73 | 17.86 | 112.85 |
| baseline (MLX stock) | 60.57 | 49.62 | 25.21 | 47.08 | 162.91 |

Candidate wins `40/40` paired blocks. Mean delta is `-57.26%`. Median delta is `-61.63%` (`2.61x`). Paired `t` is `20.48` on 39 degrees of freedom.
