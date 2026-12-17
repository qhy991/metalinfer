# qwen4_all40_r8_router_project paired receipt

compiled MetalInfer router_project against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=8, input width=2048, BF16, stable top 8 and selected softmax over 256 experts, including projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r8_router_project.json) · source SHA-256 `b72b635555db175e725ed771c2baf4e0d816bdc61da808f40c9ec227000fb583`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 306.90 | 306.13 | 11.06 | 289.02 | 336.21 |
| Baseline | 595.27 | 592.38 | 36.58 | 539.14 | 675.38 |

Candidate wins `40/40` pairs. Median change `-48.32%`. Recommendation `candidate`.

One sweep of stable top 8 and selected softmax over 256 experts, including projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
