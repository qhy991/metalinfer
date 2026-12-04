# xattn_verify_vs_mlx paired receipt

metalinfer.xattn_verify (split-KV banded verify attention, zero mask alloc) against MLX stock (materialized banded mask + mx.fast.scaled_dot_product_attention).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.4`
- Shape: `ctx=4096, R=4, Hq=32, Hkv=4, D=128, rel=16, win=4096, BF16`
- Boundary: Host wall time around mx.eval of 4 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: ctx=4096, R=4, Hq=32, Hkv=4, D=128, max_abs=0.000031

Raw samples: `evidence/receipts/xattn_verify_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 127.79 | 123.38 | 11.91 | 113.50 | 159.35 |
| baseline (MLX stock) | 174.48 | 174.34 | 19.37 | 145.35 | 252.84 |

Candidate wins `40/40` paired blocks. Mean delta is `-26.76%`. Median delta is `-29.23%` (`1.41x`). Paired `t` is `16.96` on 39 degrees of freedom.
