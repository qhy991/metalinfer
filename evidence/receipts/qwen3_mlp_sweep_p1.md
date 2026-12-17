# qwen3_mlp_sweep_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L), 28 independent MLPs`
- Warm host wall time per call. One independent sweep of 28 MLPs including gate, up and down projections, SwiGLU, dispatch, allocations and mx.eval. Excludes embedding and per-layer input normalization. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Dense feed-forward outputs equal for 28 layer(s)

[Raw paired samples](qwen3_mlp_sweep_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 666.95 | 659.21 | 39.98 | 587.78 | 751.62 |
| Baseline | 666.71 | 661.78 | 24.02 | 618.63 | 736.93 |

Candidate wins `22/40` pairs. Median change `-0.39%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
