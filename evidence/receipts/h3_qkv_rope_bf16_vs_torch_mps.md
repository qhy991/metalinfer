# h3_qkv_rope_bf16_vs_torch_mps paired receipt

metalinfer.torch.h3_qkv_rope_bf16 (single fused QKV split + Q/K RMSNorm + RoPE) against PyTorch MPS stock (unbind + FP32 RMSNorm + split-half RoPE + cat + BF16 cast).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, PyTorch `2.15.0` (MPS)
- Shape: `SEQ=1024, H=24, D=128, BF16`
- Boundary: Host wall time around torch.mps.synchronize() over 16 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (q_max=0.03125, k_max=0.03125, v_exact=True)

Raw samples: `evidence/receipts/h3_qkv_rope_bf16_vs_torch_mps.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer.torch`) | 58.30 | 57.95 | 4.27 | 52.56 | 77.19 |
| baseline (PyTorch MPS stock) | 571.88 | 566.50 | 18.55 | 555.42 | 647.40 |

Candidate wins `40/40` paired blocks. Mean delta is `-89.81%`. Median delta is `-89.77%` (`9.78x`). Paired `t` is `217.54` on 39 degrees of freedom.
