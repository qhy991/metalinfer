# qwen4_all10_r2049_sparse_step_k512 paired receipt

compiled MetalInfer sparse_step against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=2049, input width=2048, BF16, one BF16 query, contiguous KV, gated 16:2 SDPA with 128 splits, top 512 blocks, including index query scoring and selection`
- Host wall time including dispatch, temporary allocations and mx.eval over 12 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r2049_sparse_step_k512.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 148.71 | 147.96 | 9.06 | 136.24 | 176.85 |
| Baseline | 662.29 | 653.81 | 26.25 | 619.29 | 722.28 |

Candidate wins `40/40` pairs. Median change `-77.37%`. Recommendation `candidate`.

One sweep of one BF16 query, contiguous KV, gated 16:2 SDPA with 128 splits, top 512 blocks, including index query scoring and selection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
