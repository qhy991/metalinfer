# qwen3_5_mlp_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 gate, up and down projections plus SwiGLU. Includes dispatch, allocations and mx.eval. Excludes embedding and input normalization. 128 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Dense feed-forward output equal

[Raw paired samples](qwen3_5_mlp_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 12.78 | 12.91 | 0.59 | 11.55 | 14.13 |
| Baseline | 14.51 | 14.53 | 0.61 | 13.20 | 15.80 |

Candidate wins `40/40` pairs. Median change `-11.14%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
