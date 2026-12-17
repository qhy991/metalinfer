# qwen3_5_q4g64_prefill_p2048 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L)`
- Warm host wall time per call. One fresh prompt cache, model dispatch and mx.eval of all cache states. Excludes the unused final logits and cache clearing. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All prompt logits and all cache tensors equal

[Raw paired samples](qwen3_5_q4g64_prefill_p2048.json) · source SHA-256 `2c65d49d790a72d2fce86551598c2d8452b0ca01bbfa0e88a286e22c3bced54c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 260206.16 | 260308.29 | 406.68 | 259320.29 | 260923.62 |
| Baseline | 256923.50 | 256873.23 | 305.09 | 256336.21 | 257644.00 |

Candidate wins `0/40` pairs. Median change `+1.34%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference with MLX quantized projections in both arms.

The JSON includes the harness and checkpoint digests.
