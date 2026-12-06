# h3_gate_adaln_quantize_int8_vs_torch_mps paired receipt

metalinfer.torch.h3_gate_adaln_quantize_int8 (single fused gate + RMSNorm + AdaLN + INT8 quant) against PyTorch MPS stock (mod gather + gated residual + RMSNorm + AdaLN + per-row INT8 quant).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, PyTorch `2.15.0` (MPS)
- Shape: `R=1024, W=3072, SLOTS=6, BF16 -> INT8`
- Boundary: Host wall time around torch.mps.synchronize() over 20 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (res_max=0.00000, scale_max=0.00e+00, int8_max_diff=1)

Raw samples: `evidence/receipts/h3_gate_adaln_quantize_int8_vs_torch_mps.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer.torch`) | 36.55 | 36.16 | 2.81 | 33.09 | 47.93 |
| baseline (PyTorch MPS stock) | 746.49 | 738.86 | 16.19 | 736.44 | 824.21 |

Candidate wins `40/40` paired blocks. Mean delta is `-95.10%`. Median delta is `-95.11%` (`20.43x`). Paired `t` is `308.37` on 39 degrees of freedom.
