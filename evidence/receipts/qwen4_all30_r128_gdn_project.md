# qwen4_all30_r128_gdn_project paired receipt

compiled MetalInfer gdn_project against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=128, input width=2048, BF16, GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r128_gdn_project.json) · source SHA-256 `df96b1d6f0771700f6dd26c1d9d81e638e401244406378342f865613217b22f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 5835.65 | 5839.41 | 210.45 | 5443.90 | 6355.71 |
| Baseline | 11217.09 | 11245.68 | 260.20 | 10804.02 | 11587.46 |

Candidate wins `40/40` pairs. Median change `-48.07%`. Recommendation `candidate`.

One sweep of GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
