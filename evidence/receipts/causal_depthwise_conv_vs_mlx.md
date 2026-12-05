# causal_depthwise_conv_vs_mlx paired receipt

metalinfer.causal_depthwise_conv (single fused Metal launch) against MLX stock (mx.pad + mx.conv1d groups=C in FP32 + BF16 cast).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `B=1, L=512, C=6144, K=4, BF16 (FP32 accum)`
- Boundary: Host wall time around mx.eval of 24 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 1x512x6144 K=4 BF16, max_abs=0.000000

Raw samples: `evidence/receipts/causal_depthwise_conv_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 30.34 | 26.28 | 15.42 | 24.64 | 118.00 |
| baseline (MLX stock) | 106.80 | 90.86 | 83.58 | 88.16 | 616.38 |

Candidate wins `40/40` paired blocks. Mean delta is `-71.60%`. Median delta is `-71.08%` (`3.46x`). Paired `t` is `7.03` on 39 degrees of freedom.
