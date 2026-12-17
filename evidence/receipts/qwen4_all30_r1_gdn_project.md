# qwen4_all30_r1_gdn_project paired receipt

compiled MetalInfer gdn_project against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=1, input width=2048, BF16, GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r1_gdn_project.json) · source SHA-256 `d10135fef846a0bf42ae602ff20784aa189b44e9c360699850d9a3d35142d229`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2561.69 | 2555.58 | 48.78 | 2489.06 | 2709.08 |
| Baseline | 3884.35 | 3869.73 | 71.36 | 3747.15 | 4033.83 |

Candidate wins `40/40` pairs. Median change `-33.96%`. Recommendation `candidate`.

One sweep of GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, including QKV, Z, A, B and output projections. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
