# qwen4_l3_r8192_indexer paired receipt

compiled MetalInfer indexer against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=8192, input width=2048, BF16, four-head FP32 causal scores with 2048 pooled keys, excluding input preparation`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Masks and first eight block IDs match, maximum absolute score error 0

[Raw paired samples](qwen4_l3_r8192_indexer.json) · source SHA-256 `759f7af57cce8c627bce5e3331ee2f7f5594469a51630f0442e0207a3c640937`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 255.13 | 247.52 | 28.35 | 208.40 | 328.04 |
| Baseline | 1362.82 | 1361.24 | 22.91 | 1327.96 | 1471.29 |

Candidate wins `40/40` pairs. Median change `-81.82%`. Recommendation `candidate`.

One sweep of four-head FP32 causal scores with 2048 pooled keys, excluding input preparation. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
