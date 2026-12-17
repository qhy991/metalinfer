# mflux_l0_text_qkv_attention_r4096 paired receipt

MetalInfer MPP Q/K projections with RMSNorm and rotation against MLX RMSNorm and RoPE on each projection.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=4096, W=4096, heads=32/8, D=128, BF16, eps=1e-06, checkpoint rotary frequencies`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 text-encoder operator outputs equal MLX

[Raw paired samples](mflux_l0_text_qkv_attention_r4096.json) · source SHA-256 `21b1912fa79ff5c1e68a0b7aed3c7f163a27c7c0eecd72c4dd5df8dcfc57d354`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3293.26 | 3273.48 | 69.34 | 3217.44 | 3564.60 |
| Baseline | 3719.70 | 3711.79 | 44.98 | 3644.31 | 3839.10 |

Candidate wins `40/40` pairs. Median change `-11.81%`. Recommendation `candidate`.

MFLUX text weights without a config. RMS epsilon 1e-6 and causal masking are probe settings, not inferred model attributes. Includes the Q, K and V projections and causal attention. Text positions start at zero. Excludes reusable FP32 table preparation. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
