# mflux_l0_text_attention_r1024 paired receipt

MetalInfer split Q/K normalization and rotation against MLX RMSNorm and RoPE on each projection.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=1024, W=4096, heads=32/8, D=128, BF16, eps=1e-06, checkpoint rotary frequencies`
- Host wall time including dispatch, temporary allocations and mx.eval over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 text-encoder operator outputs equal MLX

[Raw paired samples](mflux_l0_text_attention_r1024.json) · source SHA-256 `f8f9e8ed8b6e7e1082175b1799a7e594d539e1047ca793ab2f18078504450337`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 162.01 | 161.11 | 4.23 | 155.91 | 173.47 |
| Baseline | 196.49 | 196.06 | 4.71 | 191.00 | 212.64 |

Candidate wins `40/40` pairs. Median change `-17.82%`. Recommendation `candidate`.

MFLUX text weights without a config. RMS epsilon 1e-6 and causal masking are probe settings, not inferred model attributes. Starts at the precomputed Q, K and V projections. Includes causal attention. Text positions start at zero. Excludes reusable FP32 table preparation. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
