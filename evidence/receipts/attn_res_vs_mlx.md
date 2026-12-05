# attn_res_vs_mlx paired receipt

metalinfer.attn_res (single two-phase softmax Metal launch) against MLX stock (mx.stack + matmul + softmax + weighted matmul).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `R=256, NS=3, Q=2, H=2048, F32`
- Boundary: Host wall time around mx.eval of 24 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: R=256 Q=2 H=2048 F32, max_abs=0.000510

Raw samples: `evidence/receipts/attn_res_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 17.50 | 15.62 | 10.50 | 13.53 | 81.54 |
| baseline (MLX stock) | 95.30 | 88.87 | 25.18 | 85.66 | 228.77 |

Candidate wins `40/40` paired blocks. Mean delta is `-81.63%`. Median delta is `-82.42%` (`5.69x`). Paired `t` is `30.11` on 39 degrees of freedom.
