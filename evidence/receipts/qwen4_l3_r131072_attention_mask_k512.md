# qwen4_l3_r131072_attention_mask_k512 paired receipt

compiled MetalInfer attention_mask against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `1 independent layers, R=131072, input width=2048, BF16, one BF16 query, contiguous KV, gated 16:2 SDPA with 1024 splits, top 512 blocks, precomputed mask`
- Host wall time including dispatch, temporary allocations and mx.eval over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_l3_r131072_attention_mask_k512.json) · source SHA-256 `1c4a48e009e77a20b9268290211e10fb48379e5cdb8dda8ebc4cbb401c739f0f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 40.95 | 40.67 | 2.83 | 35.49 | 47.91 |
| Baseline | 193.19 | 193.74 | 4.32 | 180.10 | 201.28 |

Candidate wins `40/40` pairs. Median change `-79.01%`. Recommendation `candidate`.

One sweep of one BF16 query, contiguous KV, gated 16:2 SDPA with 1024 splits, top 512 blocks, precomputed mask. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
