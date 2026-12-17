# minicpm5_2b_sampled_optimized_p128_n32_k64_p95 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=130560, FP32 sampler input, k=64, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes preparing 2045292544 extra packed bytes with peak active MLX memory increase of 2062352388 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm5_2b_sampled_optimized_p128_n32_k64_p95.json) · source SHA-256 `e0f2a50ebf0e9f3488f77bab73d788089158dee6d007c2199b02c5304b5f8718`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 213894.05 | 213670.40 | 796.55 | 212791.96 | 216005.92 |
| Baseline | 263601.01 | 262971.67 | 1966.79 | 260763.67 | 270119.75 |

Candidate wins `40/40` pairs. Median change `-18.75%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
