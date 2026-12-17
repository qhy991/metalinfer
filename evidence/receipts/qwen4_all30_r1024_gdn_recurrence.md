# qwen4_all30_r1024_gdn_recurrence paired receipt

compiled MetalInfer gdn_recurrence against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=1024, input width=2048, BF16, GDN recurrence on precomputed operands, Hk=16, Hv=32, FP32 Q/K and state, eight lanes per state row, BF16 output, excluding projections, convolution and output gate`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r1024_gdn_recurrence.json) · source SHA-256 `df96b1d6f0771700f6dd26c1d9d81e638e401244406378342f865613217b22f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 11573.35 | 11553.39 | 151.31 | 11263.19 | 11896.69 |
| Baseline | 12388.39 | 12325.28 | 257.54 | 11988.46 | 13245.90 |

Candidate wins `40/40` pairs. Median change `-6.26%`. Recommendation `candidate`.

One sweep of GDN recurrence on precomputed operands, Hk=16, Hv=32, FP32 Q/K and state, eight lanes per state row, BF16 output, excluding projections, convolution and output gate. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
