# moe_slot_m4_qmv_vs_mlx paired receipt

metalinfer.moe_slot_m4_qmv (slot_plan_m4 + M=4 shared-weight QMV) against MLX stock mx.gather_qmm(..., mode='nvfp4').

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.4`
- Shape: `R=6, E=64, top_k=8, K=2048, OUT=768, NVFP4 g16 (shared hot experts)`
- Boundary: Host wall time around mx.eval of 12 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 6x8x768 NVFP4 g16, max_abs=0.000000

Raw samples: `evidence/receipts/moe_slot_m4_qmv_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 55.27 | 43.15 | 22.93 | 41.59 | 123.84 |
| baseline (MLX stock) | 50.80 | 38.81 | 23.75 | 36.71 | 112.00 |

Candidate wins `5/40` paired blocks. Mean delta is `+8.80%`. Median delta is `+11.20%` (`0.90x`). Paired `t` is `-1.85` on 39 degrees of freedom.
