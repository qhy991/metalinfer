# qwen3_5_projections_p1 paired receipt

gdn_input_gemv against MLX-LM separate projections.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One sweep through 18 different GDN projection sets, each with its own normalized copy of the same embedding. Includes allocations, dispatch and mx.eval. Excludes normalization and recurrence. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All four projection tensors equal in 18 layers

[Raw paired samples](qwen3_5_projections_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 427.73 | 421.06 | 22.24 | 400.43 | 531.52 |
| Baseline | 423.86 | 421.30 | 15.54 | 398.59 | 453.45 |

Candidate wins `19/40` pairs. Median change `-0.06%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
