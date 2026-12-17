# inkling2_l47_r8_independent_shared_affine paired receipt

MetalInfer shared routing against MLX gather_qmm and compiled activation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `independent synthetic BF16 inputs, R=8, E=384, active=55, top_k=8, 4608 x 2304, affine Q4 g64`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock

[Raw paired samples](inkling2_l47_r8_independent_shared_affine.json) · source SHA-256 `c37641c11b8b7a1e52234c962a8fa7129ca9da67389b276ee2f53217deee374f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 993.06 | 996.71 | 37.92 | 931.54 | 1057.39 |
| Baseline | 1068.43 | 1067.21 | 29.75 | 1014.22 | 1137.99 |

Candidate wins `37/40` pairs. Median change `-6.61%`. Recommendation `candidate`.

Only selected expert slices from the local checkpoint are loaded. Both arms use the same compact indices. This measures two projections and capped SwiGLU, excluding the router and final weighted combination.

The JSON includes the harness and checkpoint digests.
