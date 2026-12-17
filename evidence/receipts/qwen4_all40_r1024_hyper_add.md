# qwen4_all40_r1024_hyper_add paired receipt

compiled MetalInfer hyper_add against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=1024, input width=8192, BF16, gated BF16 residual update and MLP four-stream read with precomputed branch and attention gates`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r1024_hyper_add.json) · source SHA-256 `f46e1f8525e20e32746e07d7f618f767022782f34fad87a1d1360527c61004de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 7560.86 | 7557.28 | 55.80 | 7452.38 | 7677.15 |
| Baseline | 17439.29 | 17432.43 | 190.60 | 17051.40 | 17907.79 |

Candidate wins `40/40` pairs. Median change `-56.65%`. Recommendation `candidate`.

One sweep of gated BF16 residual update and MLP four-stream read with precomputed branch and attention gates. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
