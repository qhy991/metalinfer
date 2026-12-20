# qwen3_5_q4g64_stock_g16g_prefix_p513_n16_shared512_we3d50960af12 paired receipt

stock MLX-LM, forked MetalInfer prefix against same stock MLX-LM, fresh prompt cache.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=513, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L), shared prefix=512, suffix=1, greedy`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fork and suffix processing versus fresh prefill of all IDs, excluding preparation of the 512-ID prefix (68288512 cache bytes), 16 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 16 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_q4g64_stock_g16g_prefix_p513_n16_shared512_we3d50960af12.json) · source SHA-256 `1524c1e348253a151109948eb27451a0a990affdee5c826f7ef6e8b1cb18e4de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 840785.91 | 839258.98 | 11735.13 | 819784.83 | 876173.58 |
| Baseline | 3117582.29 | 3121973.06 | 45735.87 | 3003718.08 | 3326680.58 |

Candidate wins `40/40` pairs. Median change `-73.12%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
