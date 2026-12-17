# inkling2_l47_r6_correlated_shared_affine paired receipt

MetalInfer shared routing against MLX gather_qmm and compiled activation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `correlated synthetic BF16 inputs, R=6, E=384, active=10, top_k=8, 4608 x 2304, affine Q4 g64`
- Host wall time including dispatch, temporary allocations and mx.eval over 5 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock

[Raw paired samples](inkling2_l47_r6_correlated_shared_affine.json) · source SHA-256 `c37641c11b8b7a1e52234c962a8fa7129ca9da67389b276ee2f53217deee374f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 406.63 | 406.97 | 4.25 | 399.35 | 416.63 |
| Baseline | 481.30 | 479.92 | 5.24 | 475.29 | 499.62 |

Candidate wins `40/40` pairs. Median change `-15.20%`. Recommendation `candidate`.

Only selected expert slices from the local checkpoint are loaded. Both arms use the same compact indices. This measures two projections and capped SwiGLU, excluding the router and final weighted combination.

The JSON includes the harness and checkpoint digests.
