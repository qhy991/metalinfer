# qwen4_all10_r65536_attention paired receipt

compiled MetalInfer attention against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `10 independent layers, R=65536, input width=2048, BF16, one BF16 query, contiguous KV, gated 16:2 SDPA with 1024 splits`
- Host wall time including dispatch, temporary allocations and mx.eval over 3 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all10_r65536_attention.json) · source SHA-256 `1c4a48e009e77a20b9268290211e10fb48379e5cdb8dda8ebc4cbb401c739f0f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1461.75 | 1450.65 | 30.81 | 1428.22 | 1562.60 |
| Baseline | 1523.23 | 1514.08 | 26.05 | 1490.50 | 1606.94 |

Candidate wins `35/40` pairs. Median change `-4.19%`. Recommendation `inconclusive`.

One sweep of one BF16 query, contiguous KV, gated 16:2 SDPA with 1024 splits. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
