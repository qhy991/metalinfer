# qwen4_all30_r1_gdn paired receipt

compiled MetalInfer gdn against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `30 independent layers, R=1, input width=2048, BF16, GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, starting from QKV, Z, A and B, excluding the output projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all30_r1_gdn.json) · source SHA-256 `d10135fef846a0bf42ae602ff20784aa189b44e9c360699850d9a3d35142d229`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 413.06 | 409.50 | 19.58 | 373.25 | 478.58 |
| Baseline | 1098.18 | 1099.97 | 42.95 | 989.56 | 1242.46 |

Candidate wins `40/40` pairs. Median change `-62.77%`. Recommendation `candidate`.

One sweep of GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, starting from QKV, Z, A and B, excluding the output projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
