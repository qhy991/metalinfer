# multirow_gemv_qkv3_vs_mlx paired receipt

metalinfer.multirow_gemv_qkv3 (1 fused routed launch) against MLX stock (3x matmul + concatenate).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.4`
- Shape: `R=4, K=2048, OUT=6144 (4096/5120/6144), BF16`
- Boundary: Host wall time around mx.eval of 16 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 4x6144 BF16, max_abs=0.000031

Raw samples: `evidence/receipts/multirow_gemv_qkv3_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 30.67 | 30.80 | 2.97 | 26.66 | 42.18 |
| baseline (MLX stock) | 39.15 | 37.26 | 12.43 | 32.15 | 105.45 |

Candidate wins `38/40` paired blocks. Mean delta is `-21.67%`. Median delta is `-17.35%` (`1.21x`). Paired `t` is `4.46` on 39 degrees of freedom.
