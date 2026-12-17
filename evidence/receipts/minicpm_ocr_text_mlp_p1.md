# minicpm_ocr_text_mlp_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 including gate, up and down projections, SwiGLU, dispatch, allocations and mx.eval. Excludes embedding and per-layer input normalization. 128 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Dense feed-forward outputs equal for 1 layer(s)

[Raw paired samples](minicpm_ocr_text_mlp_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 12.46 | 12.49 | 0.72 | 10.89 | 13.92 |
| Baseline | 14.38 | 14.28 | 0.71 | 12.90 | 15.82 |

Candidate wins `40/40` pairs. Median change `-12.54%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
