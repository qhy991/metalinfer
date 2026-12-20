# qwen3_5_q4g64_stock_g16g_sampled_p128_n16_we3d50960af12 paired receipt

stock MLX-LM, MetalInfer auto sampling against same stock MLX-LM, MetalInfer full-sort sampling.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=128, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L), V=248320, FP32 sampler input, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 16 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 16 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_q4g64_stock_g16g_sampled_p128_n16_we3d50960af12.json) · source SHA-256 `1524c1e348253a151109948eb27451a0a990affdee5c826f7ef6e8b1cb18e4de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1394508.30 | 1395109.31 | 15644.11 | 1365227.71 | 1418061.96 |
| Baseline | 1402407.20 | 1404942.54 | 18260.35 | 1370396.75 | 1430263.96 |

Candidate wins `30/40` pairs. Median change `-0.70%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
