# qwen4_l3_r4096_indexer paired receipt

compiled MetalInfer indexer against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=4096, input width=2048, BF16, four-head FP32 causal scores with 1024 pooled keys, excluding input preparation`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Masks and first eight block IDs match, maximum absolute score error 0

[Raw paired samples](qwen4_l3_r4096_indexer.json) · source SHA-256 `759f7af57cce8c627bce5e3331ee2f7f5594469a51630f0442e0207a3c640937`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 81.00 | 78.00 | 7.95 | 71.09 | 110.95 |
| Baseline | 374.68 | 374.68 | 3.31 | 365.90 | 381.21 |

Candidate wins `40/40` pairs. Median change `-79.18%`. Recommendation `candidate`.

One sweep of four-head FP32 causal scores with 1024 pooled keys, excluding input preparation. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
