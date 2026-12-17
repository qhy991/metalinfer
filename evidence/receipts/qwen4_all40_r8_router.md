# qwen4_all40_r8_router paired receipt

compiled MetalInfer router against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=8, input width=2048, BF16, stable top 8 and selected softmax over 256 experts, excluding projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r8_router.json) · source SHA-256 `759f7af57cce8c627bce5e3331ee2f7f5594469a51630f0442e0207a3c640937`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 182.16 | 180.99 | 9.58 | 162.06 | 206.44 |
| Baseline | 489.84 | 488.04 | 27.14 | 426.15 | 541.71 |

Candidate wins `40/40` pairs. Median change `-62.92%`. Recommendation `candidate`.

One sweep of stable top 8 and selected softmax over 256 experts, excluding projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
