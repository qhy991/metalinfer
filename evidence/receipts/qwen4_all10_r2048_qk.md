# qwen4_all10_r2048_qk paired receipt

compiled MetalInfer qk against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=2048, input width=2048, BF16, Q/K RMSNorm, 64-channel partial RoPE and contiguous head-major outputs, excluding projections`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r2048_qk.json) · source SHA-256 `f447c8c49d8e5d71b1ae50f78e49f02432ac6b66699f6e7e8e4fb9be7400996c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 473.35 | 470.28 | 23.54 | 441.23 | 598.67 |
| Baseline | 3843.12 | 3829.29 | 44.83 | 3782.04 | 3971.00 |

Candidate wins `40/40` pairs. Median change `-87.72%`. Recommendation `candidate`.

One sweep of Q/K RMSNorm, 64-channel partial RoPE and contiguous head-major outputs, excluding projections. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
