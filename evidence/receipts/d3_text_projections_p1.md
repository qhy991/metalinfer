# d3_text_projections_p1 paired receipt

gdn_input_gemv against MLX-LM separate projections.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One sweep through 18 different GDN projection sets, each with its own normalized copy of the same embedding. Includes allocations, dispatch and mx.eval. Excludes normalization and recurrence. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All four projection tensors equal in 18 layers

[Raw paired samples](d3_text_projections_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 395.98 | 393.06 | 14.08 | 374.43 | 434.60 |
| Baseline | 396.48 | 393.20 | 14.90 | 375.56 | 440.78 |

Candidate wins `21/40` pairs. Median change `-0.04%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
