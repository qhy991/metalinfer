# qwen3_5_nucleus_optimized_p128_n32_we9e32c2b0cd6 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes preparing 898202112 extra packed bytes with peak active MLX memory increase of 914800644 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_nucleus_optimized_p128_n32_we9e32c2b0cd6.json) · source SHA-256 `2d9a23cd81e8de7dd8a73168d420dab122f81d7df06e6e9938ea11020e10f34d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 104124.44 | 104128.31 | 258.21 | 103361.33 | 104783.25 |
| Baseline | 125470.05 | 125498.40 | 320.71 | 124849.83 | 126055.25 |

Candidate wins `40/40` pairs. Median change `-17.03%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
