# qwen3_sampled_optimized_p2080_n32_shared2048 paired receipt

MLX-LM inference view with MetalInfer auto sampling with a forked prefix against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), V=151936, k=20, p=0.95, T=0.6, seed 42, shared prefix=2048, suffix=32`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fork and suffix processing versus fresh prefill of all IDs, excluding preparation of the 2048-ID prefix (234881024 cache bytes), 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_sampled_optimized_p2080_n32_shared2048.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 104601.15 | 104548.50 | 329.31 | 104050.58 | 106301.42 |
| Baseline | 155031.31 | 154918.31 | 685.90 | 153667.92 | 156211.42 |

Candidate wins `40/40` pairs. Median change `-32.51%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
