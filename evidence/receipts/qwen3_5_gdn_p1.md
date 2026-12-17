# qwen3_5_gdn_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 GDN, from its input projections through its output projection. Includes dispatch, cache wrapper, allocations and mx.eval of output and caches. Excludes embedding, input RMSNorm and preparation of the initial 32-ID cache. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- GDN output, convolution history and FP32 state equal

[Raw paired samples](qwen3_5_gdn_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 40.00 | 39.89 | 1.68 | 37.27 | 45.20 |
| Baseline | 80.59 | 79.97 | 2.71 | 77.39 | 93.28 |

Candidate wins `40/40` pairs. Median change `-50.13%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
