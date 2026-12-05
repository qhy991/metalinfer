# h3_gate_adaln_bf16_vs_mlx paired receipt

metalinfer.h3_gate_adaln_bf16 (single fused gate + SIMD RMSNorm + AdaLN launch) against MLX stock (mod gather + gated residual + mx.fast.rms_norm + AdaLN shift/scale).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `R=1024, W=3072, SLOTS=6, BF16`
- Boundary: Host wall time around mx.eval of 20 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: R=1024 W=3072 BF16, max_abs=(gr=0.000000, out=0.031250)

Raw samples: `evidence/receipts/h3_gate_adaln_bf16_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 59.01 | 56.76 | 16.59 | 50.65 | 159.55 |
| baseline (MLX stock) | 359.71 | 339.65 | 117.91 | 333.70 | 1084.70 |

Candidate wins `40/40` paired blocks. Mean delta is `-83.60%`. Median delta is `-83.29%` (`5.98x`). Paired `t` is `18.70` on 39 degrees of freedom.
