# h3_qkv_rope_bf16_vs_mlx paired receipt

metalinfer.h3_qkv_rope_bf16 (cooperative QKV split + Q/K RMSNorm + split-half RoPE) against MLX stock (mx.split + 2x mx.fast.rms_norm + split-half RoPE with cos/sin tables).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `SEQ=1024, H=24, D=128, ROPE_HALF=64, BF16`
- Boundary: Host wall time around mx.eval of 20 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: SEQ=1024 H=24 D=128 BF16, V bit-exact, max_abs=(q=0.031250, k=0.031250)

Raw samples: `evidence/receipts/h3_qkv_rope_bf16_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 43.23 | 38.72 | 28.35 | 36.32 | 217.93 |
| baseline (MLX stock) | 349.99 | 336.83 | 79.06 | 334.73 | 836.78 |

Candidate wins `40/40` paired blocks. Mean delta is `-87.65%`. Median delta is `-88.51%` (`8.70x`). Paired `t` is `38.19` on 39 degrees of freedom.
