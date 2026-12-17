# qwen4_all10_r4097_decode_scores paired receipt

compiled MetalInfer decode_scores against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=4097, input width=2048, BF16, last index query, RMSNorm, partial RoPE and scoring against 1024 precomputed BF16 pooled keys`
- Host wall time including dispatch, temporary allocations and mx.eval over 3 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Masks and first eight block IDs match, maximum absolute score error 7.1525574e-07

[Raw paired samples](qwen4_all10_r4097_decode_scores.json) · source SHA-256 `f447c8c49d8e5d71b1ae50f78e49f02432ac6b66699f6e7e8e4fb9be7400996c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 113.89 | 113.67 | 3.57 | 106.14 | 121.14 |
| Baseline | 466.40 | 474.38 | 26.14 | 423.08 | 522.11 |

Candidate wins `40/40` pairs. Median change `-76.04%`. Recommendation `candidate`.

One sweep of last index query, RMSNorm, partial RoPE and scoring against 1024 precomputed BF16 pooled keys. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
