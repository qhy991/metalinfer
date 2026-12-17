# inkling2_l0_r1_independent_direct_dot paired receipt

MetalInfer direct routing with FP4 dot FMA against MetalInfer direct routing with separate FP4 products.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `independent synthetic BF16 inputs, R=1, E=384, active=8, top_k=8, 4608 x 2304, NVFP4 g16`
- Host wall time including dispatch, temporary allocations and mx.eval over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock

[Raw paired samples](inkling2_l0_r1_independent_direct_dot.json) · source SHA-256 `731b608c1c4205caf61d1272e428cb36930355becf15d0b9fc37fa30c6d71e0e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 93.70 | 93.61 | 1.05 | 91.78 | 96.09 |
| Baseline | 96.32 | 96.11 | 0.91 | 94.79 | 98.79 |

Candidate wins `39/40` pairs. Median change `-2.60%`. Recommendation `inconclusive`.

Only selected expert slices from the local checkpoint are loaded. Both arms use the same compact indices. This measures two projections and capped SwiGLU, excluding the router and final weighted combination.

The JSON includes the harness and checkpoint digests.
