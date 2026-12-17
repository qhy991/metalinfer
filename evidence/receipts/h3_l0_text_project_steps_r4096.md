# h3_l0_text_project_steps_r4096 paired receipt

MetalInfer MPP Q/K projections with RMSNorm and rotation against MLX projections followed by MetalInfer split_qk_norm_rope.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=4096, W=5120, heads=64/8, D=128, BF16, eps=1e-06, base=5000000.0`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 text-encoder operator outputs equal MLX

[Raw paired samples](h3_l0_text_project_steps_r4096.json) · source SHA-256 `21b1912fa79ff5c1e68a0b7aed3c7f163a27c7c0eecd72c4dd5df8dcfc57d354`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3330.08 | 3308.39 | 74.13 | 3262.77 | 3697.81 |
| Baseline | 3724.93 | 3699.90 | 90.74 | 3611.31 | 3967.27 |

Candidate wins `40/40` pairs. Median change `-10.58%`. Recommendation `candidate`.

Qwen3-VL text encoder. Includes both projections, Q/K normalization and rotation. Text positions start at zero. Excludes reusable FP32 table preparation. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
