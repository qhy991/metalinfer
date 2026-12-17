# qwen3_5_q4g64_sampled_optimized_p128_n32 paired receipt

MLX-LM inference view with MetalInfer auto sampling against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L), V=248320, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_q4g64_sampled_optimized_p128_n32.json) · source SHA-256 `2c65d49d790a72d2fce86551598c2d8452b0ca01bbfa0e88a286e22c3bced54c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 216102.94 | 216099.67 | 652.85 | 214943.42 | 218407.42 |
| Baseline | 241441.03 | 241475.33 | 517.95 | 240396.04 | 242486.71 |

Candidate wins `40/40` pairs. Median change `-10.51%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference with MLX quantized projections in both arms.

The JSON includes the harness and checkpoint digests.
