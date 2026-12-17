# qwen3_mpp_p2048 paired receipt

mpp_swiglu_gemm against MLX-LM separate projections and SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 paired projections of shape (3072, 1024) with SwiGLU. Includes dispatch, allocation and mx.eval. Excludes the down projection, embedding and input normalization. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- BF16 gate/up projections with SwiGLU match stock MLX-LM exactly

[Raw paired samples](qwen3_mpp_p2048.json) · source SHA-256 `1b9c88b85fcaa0cc07e8c5784f469ca9e1149ea5116ad3f2c4f4dcc86f5e027b`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 270.37 | 269.20 | 4.99 | 263.40 | 289.17 |
| Baseline | 277.83 | 276.75 | 6.40 | 269.97 | 310.48 |

Candidate wins `36/40` pairs. Median change `-2.73%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
