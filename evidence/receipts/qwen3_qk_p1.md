# qwen3_qk_p1 paired receipt

split_qk_norm_rope against MLX-LM separate Q/K RMSNorm and RoPE.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. First attention module with Q/K head counts 16/8, head width 128 and rotary width 128, starting position 32. Includes dispatch, allocations and mx.eval. Excludes the reusable FP32 table, embedding, input normalization and projections. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Normalized rotated Q and K match exactly

[Raw paired samples](qwen3_qk_p1.json) · source SHA-256 `594bc1d2346b9f85fd2bc323f9a621f113588b440185db4513921d8ff952ef2f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 10.49 | 10.45 | 0.39 | 9.86 | 11.28 |
| Baseline | 11.19 | 11.09 | 0.85 | 9.99 | 14.44 |

Candidate wins `33/40` pairs. Median change `-5.80%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
