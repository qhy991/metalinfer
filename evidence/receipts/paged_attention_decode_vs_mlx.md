# paged_attention_decode_vs_mlx paired receipt

metalinfer.paged_attention_decode (zero-copy direct block-table online-softmax GQA) against MLX stock (block_table KV gather + transpose + mx.fast.scaled_dot_product_attention).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.5`
- Shape: `B=4, Hq=32, Hkv=4, D=128, block_size=16, ctx=2048, BF16`
- Boundary: Host wall time around mx.eval of 12 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (max_abs=0.000061)

Raw samples: `evidence/receipts/paged_attention_decode_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 67.28 | 62.03 | 17.91 | 52.47 | 144.13 |
| baseline (MLX stock) | 129.01 | 106.70 | 87.68 | 102.09 | 646.15 |

Candidate wins `40/40` paired blocks. Mean delta is `-47.85%`. Median delta is `-41.87%` (`1.72x`). Paired `t` is `5.35` on 39 degrees of freedom.
