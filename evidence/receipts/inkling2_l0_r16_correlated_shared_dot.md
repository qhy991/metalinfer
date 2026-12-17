# inkling2_l0_r16_correlated_shared_dot paired receipt

MetalInfer shared routing with FP4 dot FMA against MetalInfer shared routing with separate FP4 products.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `correlated synthetic BF16 inputs, R=16, E=384, active=10, top_k=8, 4608 x 2304, NVFP4 g16`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock

[Raw paired samples](inkling2_l0_r16_correlated_shared_dot.json) · source SHA-256 `731b608c1c4205caf61d1272e428cb36930355becf15d0b9fc37fa30c6d71e0e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 880.71 | 879.44 | 9.90 | 861.11 | 920.75 |
| Baseline | 984.38 | 981.65 | 12.59 | 968.10 | 1037.33 |

Candidate wins `40/40` pairs. Median change `-10.41%`. Recommendation `candidate`.

Only selected expert slices from the local checkpoint are loaded. Both arms use the same compact indices. This measures two projections and capped SwiGLU, excluding the router and final weighted combination.

The JSON includes the harness and checkpoint digests.
