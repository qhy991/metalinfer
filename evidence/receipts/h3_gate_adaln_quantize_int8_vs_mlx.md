# h3_gate_adaln_quantize_int8_vs_mlx paired receipt

metalinfer.h3_gate_adaln_quantize_int8 (single fused gate + RMSNorm + AdaLN + INT8 quant) against MLX stock (mod gather + gated residual + mx.fast.rms_norm + AdaLN + per-row INT8 quant).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `R=1024, W=3072, SLOTS=6, BF16 -> INT8`
- Boundary: Host wall time around mx.eval of 20 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: R=1024 W=3072 BF16->INT8, gr bit-exact, dequant max_abs=0.064714

Raw samples: `evidence/receipts/h3_gate_adaln_quantize_int8_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 54.80 | 52.62 | 11.47 | 46.65 | 122.02 |
| baseline (MLX stock) | 416.03 | 391.65 | 113.43 | 386.21 | 1083.27 |

Candidate wins `40/40` paired blocks. Mean delta is `-86.83%`. Median delta is `-86.56%` (`7.44x`). Paired `t` is `22.29` on 39 degrees of freedom.
