# paged_attention_decode_vs_torch_mps paired receipt

metalinfer.torch.paged_attention_decode (zero-copy direct block-table online-softmax GQA) against PyTorch MPS stock (block_table KV gather + permute + F.sdpa enable_gqa=True).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, PyTorch `2.15.0` (MPS)
- Shape: `B=4, Hq=32, Hkv=4, D=128, block_size=16, ctx=2048, BF16`
- Boundary: Host wall time around torch.mps.synchronize() over 12 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (max_abs=0.000061)

Raw samples: `evidence/receipts/paged_attention_decode_vs_torch_mps.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer.torch`) | 112.74 | 113.36 | 1.58 | 109.35 | 115.77 |
| baseline (PyTorch MPS stock) | 262.42 | 262.93 | 2.54 | 257.86 | 268.38 |

Candidate wins `40/40` paired blocks. Mean delta is `-57.04%`. Median delta is `-56.89%` (`2.32x`). Paired `t` is `324.37` on 39 degrees of freedom.
