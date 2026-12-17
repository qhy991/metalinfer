# qwen4_all40_r32_router paired receipt

compiled MetalInfer router against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=32, input width=2048, BF16, stable top 8 and selected softmax over 256 experts, excluding projection`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r32_router.json) · source SHA-256 `55e4ddd7e103affabe41d7d80f0ae8cb8c1fa9980d76d6ba91bdc5deeaa8516d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 215.41 | 216.48 | 11.61 | 192.10 | 241.31 |
| Baseline | 494.08 | 490.48 | 25.27 | 447.12 | 585.77 |

Candidate wins `40/40` pairs. Median change `-55.86%`. Recommendation `candidate`.

One sweep of stable top 8 and selected softmax over 256 experts, excluding projection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
