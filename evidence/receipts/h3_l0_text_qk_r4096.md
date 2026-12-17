# h3_l0_text_qk_r4096 paired receipt

MetalInfer split Q/K normalization and rotation against MLX RMSNorm and RoPE on each projection.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=4096, W=5120, heads=64/8, D=128, BF16, eps=1e-06, base=5000000.0`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 text-encoder operator outputs equal MLX

[Raw paired samples](h3_l0_text_qk_r4096.json) · source SHA-256 `d491d0ac0920ec3b5c8d29065526a373bcf5c91ae4df8a175c9eed9608b47e65`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 251.00 | 251.16 | 7.33 | 239.02 | 273.73 |
| Baseline | 399.00 | 399.21 | 5.88 | 382.69 | 413.38 |

Candidate wins `40/40` pairs. Median change `-37.09%`. Recommendation `candidate`.

Qwen3-VL text encoder. Starts at the precomputed Q and K projections. Synthetic activations with one-dimensional text positions. Excludes input normalization, reusable FP32 table preparation, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
