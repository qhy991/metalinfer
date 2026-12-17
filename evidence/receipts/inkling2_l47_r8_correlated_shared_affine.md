# inkling2_l47_r8_correlated_shared_affine paired receipt

MetalInfer shared routing against MLX gather_qmm and compiled activation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `correlated synthetic BF16 inputs, R=8, E=384, active=12, top_k=8, 4608 x 2304, affine Q4 g64`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock

[Raw paired samples](inkling2_l47_r8_correlated_shared_affine.json) · source SHA-256 `c37641c11b8b7a1e52234c962a8fa7129ca9da67389b276ee2f53217deee374f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 522.79 | 521.99 | 5.64 | 511.78 | 540.70 |
| Baseline | 661.71 | 658.57 | 9.43 | 651.04 | 702.48 |

Candidate wins `40/40` pairs. Median change `-20.74%`. Recommendation `candidate`.

Only selected expert slices from the local checkpoint are loaded. Both arms use the same compact indices. This measures two projections and capped SwiGLU, excluding the router and final weighted combination.

The JSON includes the harness and checkpoint digests.
