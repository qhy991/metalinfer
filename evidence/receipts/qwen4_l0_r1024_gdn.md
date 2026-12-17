# qwen4_l0_r1024_gdn paired receipt

compiled MetalInfer gdn against compiled MLX primitives and MLX-LM 0.32.2 packed GDN recurrence.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=1024, input width=2048, BF16, GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, starting from QKV, Z, A and B, excluding the output projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_l0_r1024_gdn.json) · source SHA-256 `d10135fef846a0bf42ae602ff20784aa189b44e9c360699850d9a3d35142d229`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 600.76 | 588.47 | 33.15 | 578.83 | 735.16 |
| Baseline | 1017.44 | 1017.57 | 3.01 | 1012.41 | 1023.98 |

Candidate wins `40/40` pairs. Median change `-42.17%`. Recommendation `candidate`.

One sweep of GDN with 16 key heads, 32 value heads, FP32 Q/K and state, sigmoid gate, starting from QKV, Z, A and B, excluding the output projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
