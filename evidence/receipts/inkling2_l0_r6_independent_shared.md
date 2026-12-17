# inkling2_l0_r6_independent_shared paired receipt

MetalInfer shared routing against MLX gather_qmm and compiled activation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `independent synthetic BF16 inputs, R=6, E=384, active=45, top_k=8, 4608 x 2304, NVFP4 g16`
- Host wall time including dispatch, temporary allocations and mx.eval over 5 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock

[Raw paired samples](inkling2_l0_r6_independent_shared.json) · source SHA-256 `f370be331a87b12f622277abc24a37202de1872e6ad20cee816d872655b27b46`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 755.97 | 753.31 | 24.53 | 691.90 | 807.62 |
| Baseline | 833.57 | 832.82 | 20.86 | 789.36 | 869.76 |

Candidate wins `40/40` pairs. Median change `-9.55%`. Recommendation `candidate`.

Only selected expert slices from the local checkpoint are loaded. Both arms use the same compact indices. This measures two projections and capped SwiGLU, excluding the router and final weighted combination.

The JSON includes the harness and checkpoint digests.
