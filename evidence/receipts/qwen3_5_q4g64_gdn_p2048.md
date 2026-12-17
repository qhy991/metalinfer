# qwen3_5_q4g64_gdn_p2048 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 GDN, from its input projections through its output projection. Includes dispatch, cache wrapper, allocations and mx.eval of output and caches. Excludes embedding, input RMSNorm and preparation of the initial 32-ID cache. 6 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- GDN output, convolution history and FP32 state equal

[Raw paired samples](qwen3_5_q4g64_gdn_p2048.json) · source SHA-256 `2c65d49d790a72d2fce86551598c2d8452b0ca01bbfa0e88a286e22c3bced54c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2922.43 | 2920.23 | 27.76 | 2869.92 | 2981.77 |
| Baseline | 3321.99 | 3310.94 | 50.22 | 3231.45 | 3472.74 |

Candidate wins `40/40` pairs. Median change `-11.80%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference with MLX quantized projections in both arms.

The JSON includes the harness and checkpoint digests.
