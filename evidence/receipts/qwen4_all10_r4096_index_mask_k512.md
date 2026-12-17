# qwen4_all10_r4096_index_mask_k512 paired receipt

compiled MetalInfer index_mask against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=4096, input width=2048, BF16, four-head FP32 causal scores with 1024 pooled keys, excluding input preparation, stable top 512 blocks expanded to a Boolean token mask`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r4096_index_mask_k512.json) · source SHA-256 `54761f41c93befa7a94a1b786b232e0727209b7df0fb5425f65ca1b4670645bd`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 826.58 | 815.19 | 55.56 | 742.46 | 957.17 |
| Baseline | 6202.19 | 6180.44 | 88.73 | 6085.00 | 6411.98 |

Candidate wins `40/40` pairs. Median change `-86.81%`. Recommendation `candidate`.

One sweep of four-head FP32 causal scores with 1024 pooled keys, excluding input preparation, stable top 512 blocks expanded to a Boolean token mask. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
