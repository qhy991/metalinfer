# interleaved_qk_norm_rope_vs_mlx paired receipt

metalinfer.interleaved_qk_norm_rope (single fused Q/K RMSNorm + RoPE + transpose) against MLX stock (2x mx.fast.rms_norm + interleaved RoPE + 2x transpose).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `B=1, L=1024, H=24, D=128, BF16`
- Boundary: Host wall time around mx.eval of 16 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: B=1 L=1024 H=24 D=128 BF16, max_abs=(q=0.000000, k=0.000000)

Raw samples: `evidence/receipts/interleaved_qk_norm_rope_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 55.55 | 56.07 | 17.63 | 38.62 | 141.15 |
| baseline (MLX stock) | 518.80 | 454.83 | 195.36 | 368.22 | 1486.31 |

Candidate wins `40/40` paired blocks. Mean delta is `-89.29%`. Median delta is `-87.67%` (`8.11x`). Paired `t` is `16.14` on 39 degrees of freedom.
