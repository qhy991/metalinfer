# qwen4_l0_r1_hyper paired receipt

compiled MetalInfer hyper against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=1, input width=8192, BF16, four-stream attention hyper-connection read, including both injection gates and mix`
- Host wall time including dispatch, temporary allocations and mx.eval over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_l0_r1_hyper.json) · source SHA-256 `759f7af57cce8c627bce5e3331ee2f7f5594469a51630f0442e0207a3c640937`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 13.38 | 13.34 | 0.67 | 12.06 | 15.24 |
| Baseline | 25.42 | 24.95 | 1.63 | 23.17 | 29.44 |

Candidate wins `40/40` pairs. Median change `-46.54%`. Recommendation `candidate`.

One sweep of four-stream attention hyper-connection read, including both injection gates and mix. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
