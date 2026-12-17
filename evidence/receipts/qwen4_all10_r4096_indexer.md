# qwen4_all10_r4096_indexer paired receipt

compiled MetalInfer indexer against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=4096, input width=2048, BF16, four-head FP32 causal scores with 1024 pooled keys, excluding input preparation`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Masks and first eight block IDs match, maximum absolute score error 0

[Raw paired samples](qwen4_all10_r4096_indexer.json) · source SHA-256 `759f7af57cce8c627bce5e3331ee2f7f5594469a51630f0442e0207a3c640937`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 493.44 | 464.12 | 63.58 | 416.62 | 642.50 |
| Baseline | 2728.77 | 2724.91 | 20.98 | 2701.81 | 2813.73 |

Candidate wins `40/40` pairs. Median change `-82.97%`. Recommendation `candidate`.

One sweep of four-head FP32 causal scores with 1024 pooled keys, excluding input preparation. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
