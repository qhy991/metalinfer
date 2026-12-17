# qwen3_qk_p2048 paired receipt

split_qk_norm_rope against MLX-LM separate Q/K RMSNorm and RoPE.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. First attention module with Q/K head counts 16/8, head width 128 and rotary width 128, starting position 32. Includes dispatch, allocations and mx.eval. Excludes the reusable FP32 table, embedding, input normalization and projections. 6 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Normalized rotated Q and K match exactly

[Raw paired samples](qwen3_qk_p2048.json) · source SHA-256 `594bc1d2346b9f85fd2bc323f9a621f113588b440185db4513921d8ff952ef2f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 60.55 | 60.74 | 2.23 | 56.05 | 64.78 |
| Baseline | 97.41 | 97.59 | 2.40 | 91.93 | 104.32 |

Candidate wins `40/40` pairs. Median change `-37.76%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
