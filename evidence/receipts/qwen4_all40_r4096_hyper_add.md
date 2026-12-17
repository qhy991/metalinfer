# qwen4_all40_r4096_hyper_add paired receipt

compiled MetalInfer hyper_add against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=4096, input width=8192, BF16, gated BF16 residual update and MLP four-stream read with precomputed branch and attention gates`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r4096_hyper_add.json) · source SHA-256 `f46e1f8525e20e32746e07d7f618f767022782f34fad87a1d1360527c61004de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 25957.58 | 25943.42 | 329.32 | 25348.50 | 26944.10 |
| Baseline | 68705.73 | 68567.40 | 1558.82 | 66155.75 | 75633.88 |

Candidate wins `40/40` pairs. Median change `-62.16%`. Recommendation `candidate`.

One sweep of gated BF16 residual update and MLP four-stream read with precomputed branch and attention gates. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
