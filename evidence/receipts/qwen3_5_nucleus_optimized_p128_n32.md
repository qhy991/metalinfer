# qwen3_5_nucleus_optimized_p128_n32 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes preparing 898110976 extra packed bytes with peak active MLX memory increase of 914702340 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_nucleus_optimized_p128_n32.json) · source SHA-256 `f0866048508b5a1768ca09fb89d1a5dddf48784d02c618690267973d8c83b8a0`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 103875.91 | 103691.04 | 948.11 | 103246.67 | 109414.50 |
| Baseline | 124127.85 | 123435.17 | 2568.56 | 122831.67 | 137879.29 |

Candidate wins `40/40` pairs. Median change `-16.00%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
