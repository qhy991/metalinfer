# qwen4_all10_r32768_decode_mask_k512 paired receipt

compiled MetalInfer decode_mask against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=32768, input width=2048, BF16, last index query, RMSNorm, partial RoPE and scoring against 8192 precomputed BF16 pooled keys, stable top 512 blocks and Boolean mask with 0 extra tokens`
- Host wall time including dispatch, temporary allocations and mx.eval over 12 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r32768_decode_mask_k512.json) · source SHA-256 `f447c8c49d8e5d71b1ae50f78e49f02432ac6b66699f6e7e8e4fb9be7400996c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 74.29 | 74.18 | 1.82 | 71.69 | 79.65 |
| Baseline | 702.45 | 698.52 | 19.00 | 678.40 | 747.10 |

Candidate wins `40/40` pairs. Median change `-89.38%`. Recommendation `candidate`.

One sweep of last index query, RMSNorm, partial RoPE and scoring against 8192 precomputed BF16 pooled keys, stable top 512 blocks and Boolean mask with 0 extra tokens. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
