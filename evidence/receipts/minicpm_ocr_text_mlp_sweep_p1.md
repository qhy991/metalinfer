# minicpm_ocr_text_mlp_sweep_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L), 24 independent MLPs`
- Warm host wall time per call. One independent sweep of 24 MLPs including gate, up and down projections, SwiGLU, dispatch, allocations and mx.eval. Excludes embedding and per-layer input normalization. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Dense feed-forward outputs equal for 24 layer(s)

[Raw paired samples](minicpm_ocr_text_mlp_sweep_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 654.16 | 639.83 | 47.46 | 592.09 | 840.69 |
| Baseline | 662.38 | 660.75 | 15.98 | 623.32 | 706.81 |

Candidate wins `27/40` pairs. Median change `-3.16%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
