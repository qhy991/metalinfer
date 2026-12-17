# qwen4_all40_r32_router_project paired receipt

compiled MetalInfer router_project against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=32, input width=2048, BF16, stable top 8 and selected softmax over 256 experts, including projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r32_router_project.json) · source SHA-256 `759f7af57cce8c627bce5e3331ee2f7f5594469a51630f0442e0207a3c640937`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 319.00 | 317.62 | 13.34 | 295.79 | 360.27 |
| Baseline | 628.98 | 625.97 | 39.89 | 559.44 | 728.81 |

Candidate wins `40/40` pairs. Median change `-49.26%`. Recommendation `candidate`.

One sweep of stable top 8 and selected softmax over 256 experts, including projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
