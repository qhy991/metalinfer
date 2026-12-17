# qwen3_5_mpp_p2048 paired receipt

mpp_swiglu_gemm against MLX-LM separate projections and SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 paired projections of shape (3584, 1024) with SwiGLU. Includes dispatch, allocation and mx.eval. Excludes the down projection, embedding and input normalization. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- BF16 gate/up projections with SwiGLU match stock MLX-LM exactly

[Raw paired samples](qwen3_5_mpp_p2048.json) · source SHA-256 `1b9c88b85fcaa0cc07e8c5784f469ca9e1149ea5116ad3f2c4f4dcc86f5e027b`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 306.44 | 305.29 | 7.36 | 296.48 | 334.57 |
| Baseline | 321.28 | 321.25 | 3.24 | 313.52 | 333.42 |

Candidate wins `38/40` pairs. Median change `-4.97%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
