# mflux_l35_text_qk_r512 paired receipt

MetalInfer split Q/K normalization and rotation against MLX RMSNorm and RoPE on each projection.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=512, W=4096, heads=32/8, D=128, BF16, eps=1e-06, checkpoint rotary frequencies`
- Host wall time including dispatch, temporary allocations and mx.eval over 16 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 text-encoder operator outputs equal MLX

[Raw paired samples](mflux_l35_text_qk_r512.json) · source SHA-256 `f8f9e8ed8b6e7e1082175b1799a7e594d539e1047ca793ab2f18078504450337`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 26.97 | 26.93 | 0.68 | 25.48 | 28.36 |
| Baseline | 40.70 | 40.62 | 1.28 | 39.01 | 47.29 |

Candidate wins `40/40` pairs. Median change `-33.70%`. Recommendation `candidate`.

MFLUX text weights without a config. RMS epsilon 1e-6 and causal masking are probe settings, not inferred model attributes. Starts at the precomputed Q and K projections. Text positions start at zero. Excludes reusable FP32 table preparation. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
