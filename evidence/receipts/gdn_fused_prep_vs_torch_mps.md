# gdn_fused_prep_vs_torch_mps paired receipt

metalinfer.torch.gdn_fused_prep (single fused causal conv1d + SiLU + split + L2-norm) against PyTorch MPS stock (F.pad + F.conv1d groups=C + F.silu + split + L2-norm).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, PyTorch `2.15.0` (MPS)
- Shape: `T=512, Hk=16, Hv=16, Dk=128, Dv=128, S=4, BF16`
- Boundary: Host wall time around torch.mps.synchronize() over 16 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (q_max=0.00006, k_max=0.00098, v_max=0.00000)

Raw samples: `evidence/receipts/gdn_fused_prep_vs_torch_mps.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer.torch`) | 38.70 | 34.66 | 15.83 | 31.69 | 96.58 |
| baseline (PyTorch MPS stock) | 261.30 | 248.84 | 52.88 | 246.06 | 568.45 |

Candidate wins `40/40` paired blocks. Mean delta is `-85.19%`. Median delta is `-86.07%` (`7.18x`). Paired `t` is `30.69` on 39 degrees of freedom.
