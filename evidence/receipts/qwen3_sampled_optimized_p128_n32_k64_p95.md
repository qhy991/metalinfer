# qwen3_sampled_optimized_p128_n32_k64_p95 paired receipt

MLX-LM inference view with MetalInfer auto sampling against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=151936, FP32 sampler input, k=64, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_sampled_optimized_p128_n32_k64_p95.json) · source SHA-256 `f0866048508b5a1768ca09fb89d1a5dddf48784d02c618690267973d8c83b8a0`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 91403.56 | 91411.54 | 189.09 | 91057.79 | 92171.50 |
| Baseline | 101722.17 | 101720.50 | 163.92 | 101315.17 | 102076.58 |

Candidate wins `40/40` pairs. Median change `-10.13%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
