# minicpm5_2b_mlp_sweep_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L), 42 independent MLPs`
- Warm host wall time per call. One independent sweep of 42 MLPs including gate, up and down projections, SwiGLU, dispatch, allocations and mx.eval. Excludes embedding and per-layer input normalization. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Dense feed-forward outputs equal for 42 layer(s)

[Raw paired samples](minicpm5_2b_mlp_sweep_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3370.51 | 3378.70 | 79.07 | 3222.22 | 3522.48 |
| Baseline | 3316.90 | 3253.06 | 135.69 | 3180.07 | 3687.31 |

Candidate wins `10/40` pairs. Median change `+3.86%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
