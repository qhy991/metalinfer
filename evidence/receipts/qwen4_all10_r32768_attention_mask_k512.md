# qwen4_all10_r32768_attention_mask_k512 paired receipt

compiled MetalInfer attention_mask against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=32768, input width=2048, BF16, one BF16 query, contiguous KV, gated 16:2 SDPA with 512 splits, top 512 blocks, precomputed mask`
- Host wall time including dispatch, temporary allocations and mx.eval over 3 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r32768_attention_mask_k512.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 212.54 | 212.10 | 5.75 | 200.92 | 237.00 |
| Baseline | 620.61 | 620.80 | 17.46 | 582.38 | 671.49 |

Candidate wins `40/40` pairs. Median change `-65.83%`. Recommendation `candidate`.

One sweep of one BF16 query, contiguous KV, gated 16:2 SDPA with 512 splits, top 512 blocks, precomputed mask. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
