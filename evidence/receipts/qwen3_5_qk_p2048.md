# qwen3_5_qk_p2048 paired receipt

split_qk_norm_rope against MLX-LM separate Q/K RMSNorm and RoPE.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. First attention module with Q/K head counts 8/2, head width 256 and rotary width 64, starting position 32. Includes dispatch, allocations and mx.eval. Excludes the reusable FP32 table, embedding, input normalization and projections. 6 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Normalized rotated Q and K match exactly

[Raw paired samples](qwen3_5_qk_p2048.json) · source SHA-256 `594bc1d2346b9f85fd2bc323f9a621f113588b440185db4513921d8ff952ef2f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 57.36 | 57.31 | 2.11 | 53.75 | 65.34 |
| Baseline | 91.61 | 91.67 | 2.59 | 86.53 | 98.72 |

Candidate wins `40/40` pairs. Median change `-37.49%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
