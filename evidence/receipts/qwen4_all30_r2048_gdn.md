# qwen4_all30_r2048_gdn paired receipt

compiled MetalInfer gdn against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=2048, input width=2048, BF16, GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, starting from QKV, Z, A and B, excluding the output projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r2048_gdn.json) · source SHA-256 `df96b1d6f0771700f6dd26c1d9d81e638e401244406378342f865613217b22f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 27712.88 | 27594.44 | 665.41 | 26516.35 | 29111.15 |
| Baseline | 60058.72 | 59797.93 | 655.54 | 59682.85 | 62322.10 |

Candidate wins `40/40` pairs. Median change `-53.85%`. Recommendation `candidate`.

One sweep of GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, starting from QKV, Z, A and B, excluding the output projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
