# moe_slot_m4_qmv_swiglu_vs_mlx paired receipt

metalinfer.moe_slot_m4_qmv_swiglu (slot_plan_m4 + fused M=4 QMV + capped SwiGLU) against MLX stock mx.gather_qmm(..., mode='nvfp4') + capped SwiGLU.

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, MLX `0.32.4`
- Shape: `R=6, E=64, top_k=8, K=2048, OUT=1536->768, NVFP4 g16 (shared hot experts)`
- Boundary: Host wall time around mx.eval of 12 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: 6x8x768 fused gate+up+SwiGLU NVFP4 g16, max_abs=0.000000

Raw samples: `evidence/receipts/moe_slot_m4_qmv_swiglu_vs_mlx.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer`) | 80.90 | 74.13 | 19.55 | 65.15 | 148.18 |
| baseline (MLX stock) | 100.65 | 86.58 | 23.11 | 82.39 | 158.09 |

Candidate wins `38/40` paired blocks. Mean delta is `-19.62%`. Median delta is `-14.38%` (`1.17x`). Paired `t` is `7.45` on 39 degrees of freedom.
