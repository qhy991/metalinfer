# h3_l0_text_project_steps_r2048 paired receipt

MetalInfer MPP Q/K projections with RMSNorm and rotation against MLX projections followed by MetalInfer split_qk_norm_rope.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=2048, W=5120, heads=64/8, D=128, BF16, eps=1e-06, base=5000000.0`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 text-encoder operator outputs equal MLX

[Raw paired samples](h3_l0_text_project_steps_r2048.json) · source SHA-256 `21b1912fa79ff5c1e68a0b7aed3c7f163a27c7c0eecd72c4dd5df8dcfc57d354`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1679.81 | 1654.40 | 56.75 | 1630.12 | 1868.36 |
| Baseline | 1887.53 | 1892.19 | 48.34 | 1796.56 | 2007.12 |

Candidate wins `39/40` pairs. Median change `-12.57%`. Recommendation `candidate`.

Qwen3-VL text encoder. Includes both projections, Q/K normalization and rotation. Text positions start at zero. Excludes reusable FP32 table preparation. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
