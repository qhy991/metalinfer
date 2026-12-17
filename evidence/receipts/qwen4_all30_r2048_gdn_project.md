# qwen4_all30_r2048_gdn_project paired receipt

compiled MetalInfer gdn_project against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=2048, input width=2048, BF16, GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r2048_gdn_project.json) · source SHA-256 `df96b1d6f0771700f6dd26c1d9d81e638e401244406378342f865613217b22f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 60887.93 | 61110.67 | 1040.72 | 58999.27 | 62952.75 |
| Baseline | 86745.57 | 86376.52 | 899.79 | 85424.46 | 90016.67 |

Candidate wins `40/40` pairs. Median change `-29.25%`. Recommendation `candidate`.

One sweep of GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
