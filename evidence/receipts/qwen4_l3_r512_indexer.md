# qwen4_l3_r512_indexer paired receipt

compiled MetalInfer indexer against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=512, input width=2048, BF16, four-head FP32 causal scores with 128 pooled keys, excluding input preparation`
- Host wall time including dispatch, temporary allocations and mx.eval over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Masks and first eight block IDs match, maximum absolute score error 0

[Raw paired samples](qwen4_l3_r512_indexer.json) · source SHA-256 `759f7af57cce8c627bce5e3331ee2f7f5594469a51630f0442e0207a3c640937`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 8.06 | 8.03 | 0.23 | 7.65 | 8.60 |
| Baseline | 24.69 | 24.59 | 0.38 | 24.05 | 25.62 |

Candidate wins `40/40` pairs. Median change `-67.37%`. Recommendation `candidate`.

One sweep of four-head FP32 causal scores with 128 pooled keys, excluding input preparation. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
