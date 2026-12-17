# d3_text_mlp_sweep_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L), 24 independent MLPs`
- Warm host wall time per call. One independent sweep of 24 MLPs including gate, up and down projections, SwiGLU, dispatch, allocations and mx.eval. Excludes embedding and per-layer input normalization. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Dense feed-forward outputs equal for 24 layer(s)

[Raw paired samples](d3_text_mlp_sweep_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 693.03 | 692.55 | 55.15 | 589.40 | 831.26 |
| Baseline | 695.38 | 694.06 | 36.42 | 643.93 | 772.10 |

Candidate wins `23/40` pairs. Median change `-0.22%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
