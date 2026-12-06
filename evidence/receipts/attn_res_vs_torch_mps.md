# attn_res_vs_torch_mps paired receipt

metalinfer.torch.attn_res (single fused two-phase softmax attention-residual mix) against PyTorch MPS stock (stack + matmul + softmax + weighted matmul).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, PyTorch `2.15.0` (MPS)
- Shape: `R=256, NS=3, Q=2, H=2048, F32`
- Boundary: Host wall time around torch.mps.synchronize() over 24 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (max_abs=0.000000)

Raw samples: `evidence/receipts/attn_res_vs_torch_mps.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer.torch`) | 20.10 | 18.96 | 3.66 | 17.79 | 32.59 |
| baseline (PyTorch MPS stock) | 104.89 | 100.35 | 16.30 | 95.57 | 161.60 |

Candidate wins `40/40` paired blocks. Mean delta is `-80.83%`. Median delta is `-81.10%` (`5.29x`). Paired `t` is `42.18` on 39 degrees of freedom.
