# paged_kv_write_vs_torch_mps paired receipt

metalinfer.torch.paged_kv_write (single fused zero-copy in-place Metal scatter) against PyTorch MPS stock (slot div/mod + k_cache[blk, off] = key; v_cache[blk, off] = val).

- Device: `applegpu_g17d` (Apple M5 Ultra), Darwin 27.2.1, PyTorch `2.15.0` (MPS)
- Shape: `T=64, pool=512x16, Hkv=8, D=128, BF16 (in-place)`
- Boundary: Host wall time around torch.mps.synchronize() over 40 queued launches, amortized per launch (us); warmup excluded
- Blocks: 40, alternating AB and BA order
- Parity: PASS (bit-exact max_abs=0.0, in-place data_ptr unchanged)

Raw samples: `evidence/receipts/paged_kv_write_vs_torch_mps.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate (`metalinfer.torch`) | 10.11 | 9.95 | 1.00 | 8.88 | 12.56 |
| baseline (PyTorch MPS stock) | 34.35 | 30.88 | 7.96 | 27.69 | 54.12 |

Candidate wins `40/40` paired blocks. Mean delta is `-70.56%`. Median delta is `-67.77%` (`3.10x`). Paired `t` is `21.74` on 39 degrees of freedom.
