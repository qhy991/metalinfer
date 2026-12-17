# minicpm5_2b_nucleus_optimized_p128_n32 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=130560, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes preparing 2045292544 extra packed bytes with peak active MLX memory increase of 2062352388 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm5_2b_nucleus_optimized_p128_n32.json) · source SHA-256 `2d9a23cd81e8de7dd8a73168d420dab122f81d7df06e6e9938ea11020e10f34d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 217285.26 | 217241.29 | 275.68 | 216819.83 | 217998.67 |
| Baseline | 264753.28 | 264279.85 | 2769.32 | 260355.04 | 277666.58 |

Candidate wins `40/40` pairs. Median change `-17.80%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
