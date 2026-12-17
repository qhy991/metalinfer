# qwen4_all30_r1024_gdn_project paired receipt

compiled MetalInfer gdn_project against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=1024, input width=2048, BF16, GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r1024_gdn_project.json) · source SHA-256 `df96b1d6f0771700f6dd26c1d9d81e638e401244406378342f865613217b22f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 30521.41 | 30579.46 | 377.11 | 29816.40 | 31413.02 |
| Baseline | 43666.98 | 43545.21 | 518.15 | 42597.71 | 44959.29 |

Candidate wins `40/40` pairs. Median change `-29.78%`. Recommendation `candidate`.

One sweep of GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
