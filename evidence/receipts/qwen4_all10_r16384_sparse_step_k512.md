# qwen4_all10_r16384_sparse_step_k512 paired receipt

compiled MetalInfer sparse_step against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=16384, input width=2048, BF16, one BF16 query, contiguous KV, gated 16:2 SDPA with 512 splits, top 512 blocks, including index query scoring and selection`
- Host wall time including dispatch, temporary allocations and mx.eval over 3 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r16384_sparse_step_k512.json) · source SHA-256 `1c4a48e009e77a20b9268290211e10fb48379e5cdb8dda8ebc4cbb401c739f0f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 283.63 | 281.56 | 13.25 | 267.12 | 327.96 |
| Baseline | 1026.51 | 1011.36 | 42.06 | 958.44 | 1140.22 |

Candidate wins `40/40` pairs. Median change `-72.16%`. Recommendation `candidate`.

One sweep of one BF16 query, contiguous KV, gated 16:2 SDPA with 512 splits, top 512 blocks, including index query scoring and selection. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
