# qwen3_5_q4g64_generate_p2048_n32 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_q4g64_generate_p2048_n32.json) · source SHA-256 `2c65d49d790a72d2fce86551598c2d8452b0ca01bbfa0e88a286e22c3bced54c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 459276.31 | 459287.71 | 619.59 | 457778.83 | 460797.58 |
| Baseline | 478100.21 | 479479.81 | 4654.49 | 468135.62 | 484476.38 |

Candidate wins `40/40` pairs. Median change `-4.21%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference with MLX quantized projections in both arms.

The JSON includes the harness and checkpoint digests.
