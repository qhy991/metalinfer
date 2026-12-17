# qwen3_nucleus_optimized_p128_n32 paired receipt

MLX-LM inference view with MetalInfer auto sampling against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=151936, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_nucleus_optimized_p128_n32.json) · source SHA-256 `2d9a23cd81e8de7dd8a73168d420dab122f81d7df06e6e9938ea11020e10f34d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 99812.02 | 99759.90 | 283.98 | 99343.25 | 100839.46 |
| Baseline | 103827.45 | 103870.46 | 252.72 | 103368.54 | 104299.25 |

Candidate wins `40/40` pairs. Median change `-3.96%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
