# inkling2_l0_r8_independent_shared paired receipt

MetalInfer shared routing against MLX gather_qmm and compiled activation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `independent synthetic BF16 inputs, R=8, E=384, active=61, top_k=8, 4608 x 2304, NVFP4 g16`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock

[Raw paired samples](inkling2_l0_r8_independent_shared.json) · source SHA-256 `bdc3ded7e57870a4ba6fe29f751c0c6fa734b4991c1ce7bcade5a45c5fea7d05`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1005.99 | 1014.68 | 37.59 | 941.80 | 1070.08 |
| Baseline | 1100.14 | 1095.70 | 31.15 | 1033.97 | 1162.29 |

Candidate wins `38/40` pairs. Median change `-7.39%`. Recommendation `candidate`.

Only selected expert slices from the local checkpoint are loaded. Both arms use the same compact indices. This measures two projections and capped SwiGLU, excluding the router and final weighted combination.

The JSON includes the harness and checkpoint digests.
