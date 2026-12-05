# gated_residual_layer_norm_modulate_4096_vs_mlx paired receipt

metalinfer.gated_residual_layer_norm_modulate_4096 (single fused tanh-gate + LayerNorm + AdaLN) against MLX stock (tanh + gated residual + mx.fast.layer_norm + (1 + mod)).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `B=1, T=1024, D=4096, BF16`
- Boundary: Host wall time around mx.eval of 20 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 1x1024x4096 BF16, x1 bit-exact, out max_abs=0.007812

Raw samples: `evidence/receipts/gated_residual_layer_norm_modulate_4096_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 58.73 | 54.72 | 26.36 | 50.85 | 220.40 |
| baseline (MLX stock) | 108.04 | 105.78 | 14.05 | 104.05 | 194.42 |

Candidate wins `39/40` paired blocks. Mean delta is `-45.64%`. Median delta is `-48.26%` (`1.93x`). Paired `t` is `24.93` on 39 degrees of freedom.
