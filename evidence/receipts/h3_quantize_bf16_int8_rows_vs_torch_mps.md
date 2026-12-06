# h3_quantize_bf16_int8_rows_vs_torch_mps paired receipt

metalinfer.torch.h3_quantize_bf16_int8_rows (single-pass SIMD amax + int8 quant) against PyTorch MPS stock (float + abs + amax + clamp + round + int8 cast).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, PyTorch `2.15.0` (MPS)
- Shape: `R=1024, W=3072, BF16 -> INT8 + FP32 scale`
- Boundary: Host wall time around torch.mps.synchronize() over 24 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (scale_max_abs=0.00e+00, int8_max_diff=1)

Raw samples: `evidence/receipts/h3_quantize_bf16_int8_rows_vs_torch_mps.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer.torch`) | 21.53 | 22.00 | 0.81 | 20.21 | 23.33 |
| baseline (PyTorch MPS stock) | 148.71 | 149.04 | 0.74 | 147.58 | 150.57 |

Candidate wins `40/40` paired blocks. Mean delta is `-85.53%`. Median delta is `-85.24%` (`6.78x`). Paired `t` is `1207.03` on 39 degrees of freedom.
