# qwen4_all10_r4096_mask_k512 paired receipt

compiled MetalInfer mask against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=4096, input width=2048, BF16, precomputed FP32 scores over 1024 pooled keys, stable top 512 blocks expanded to a Boolean token mask`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r4096_mask_k512.json) · source SHA-256 `54761f41c93befa7a94a1b786b232e0727209b7df0fb5425f65ca1b4670645bd`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 442.43 | 442.96 | 13.89 | 418.67 | 491.38 |
| Baseline | 3591.02 | 3584.27 | 50.41 | 3508.06 | 3711.35 |

Candidate wins `40/40` pairs. Median change `-87.64%`. Recommendation `candidate`.

One sweep of precomputed FP32 scores over 1024 pooled keys, stable top 512 blocks expanded to a Boolean token mask. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
