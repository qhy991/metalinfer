# h3_quantize_bf16_int8_rows_vs_mlx paired receipt

metalinfer.h3_quantize_bf16_int8_rows (single SIMD max-abs + INT8 quant launch) against MLX stock (abs-max + scale + round + clip + int8 cast).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `R=1024, W=3072, BF16 -> INT8 + F32 scale`
- Boundary: Host wall time around mx.eval of 24 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 1024x3072 BF16->INT8, scale max_abs=0.00e+00, q max_diff=0

Raw samples: `evidence/receipts/h3_quantize_bf16_int8_rows_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 18.48 | 16.23 | 8.47 | 15.14 | 60.82 |
| baseline (MLX stock) | 165.99 | 149.81 | 69.51 | 147.66 | 588.17 |

Candidate wins `40/40` paired blocks. Mean delta is `-88.87%`. Median delta is `-89.17%` (`9.23x`). Paired `t` is `14.94` on 39 degrees of freedom.
