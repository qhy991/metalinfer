# qwen4_all10_r1024_attention paired receipt

compiled MetalInfer attention against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=1024, input width=2048, BF16, one BF16 query, contiguous KV, gated 16:2 SDPA with 128 splits`
- Host wall time including dispatch, temporary allocations and mx.eval over 3 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r1024_attention.json) · source SHA-256 `1c4a48e009e77a20b9268290211e10fb48379e5cdb8dda8ebc4cbb401c739f0f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 140.82 | 140.28 | 3.55 | 135.29 | 148.61 |
| Baseline | 208.04 | 207.72 | 4.90 | 200.04 | 224.07 |

Candidate wins `40/40` pairs. Median change `-32.46%`. Recommendation `candidate`.

One sweep of one BF16 query, contiguous KV, gated 16:2 SDPA with 128 splits. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
