# qwen3_5_sampled_optimized_p128_n32 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes preparing 898110976 extra packed bytes with peak active MLX memory increase of 914702340 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_sampled_optimized_p128_n32.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 89433.13 | 89446.42 | 201.64 | 88955.21 | 89926.50 |
| Baseline | 122977.67 | 122885.00 | 452.45 | 122379.71 | 125329.92 |

Candidate wins `40/40` pairs. Median change `-27.21%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
