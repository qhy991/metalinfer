# moe_swiglu_scaled_vs_mlx paired receipt

metalinfer.moe_swiglu_scaled (single fused Metal launch) against MLX stock (expert scale gather + softcapped tanh SwiGLU).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `P=256, I=768, E=64, BF16 (softcap=7.0, NVFP4 scale)`
- Boundary: Host wall time around mx.eval of 32 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 256x768 BF16, max_abs=0.000244

Raw samples: `evidence/receipts/moe_swiglu_scaled_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 12.76 | 11.39 | 5.22 | 10.43 | 32.06 |
| baseline (MLX stock) | 41.87 | 39.82 | 7.00 | 38.21 | 73.39 |

Candidate wins `40/40` paired blocks. Mean delta is `-69.53%`. Median delta is `-71.39%` (`3.50x`). Paired `t` is `68.72` on 39 degrees of freedom.
