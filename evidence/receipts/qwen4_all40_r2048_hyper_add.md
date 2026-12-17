# qwen4_all40_r2048_hyper_add paired receipt

compiled MetalInfer hyper_add against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=2048, input width=8192, BF16, gated BF16 residual update and MLP four-stream read with precomputed branch and attention gates`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r2048_hyper_add.json) · source SHA-256 `f46e1f8525e20e32746e07d7f618f767022782f34fad87a1d1360527c61004de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 14856.84 | 14855.86 | 153.47 | 14554.81 | 15125.69 |
| Baseline | 34716.94 | 34562.53 | 653.01 | 33609.92 | 35965.44 |

Candidate wins `40/40` pairs. Median change `-57.02%`. Recommendation `candidate`.

One sweep of gated BF16 residual update and MLP four-stream read with precomputed branch and attention gates. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
