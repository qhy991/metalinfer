# qwen3_5_mpp_p8192 paired receipt

mpp_swiglu_gemm against MLX-LM separate projections and SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=8192, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 paired projections of shape (3584, 1024) with SwiGLU. Includes dispatch, allocation and mx.eval. Excludes the down projection, embedding and input normalization. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- BF16 gate/up projections with SwiGLU match stock MLX-LM exactly

[Raw paired samples](qwen3_5_mpp_p8192.json) · source SHA-256 `af27e81dace886d78629b96b2a9a73a3b1fc3516aa760f6823091fbea79cab0d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1167.50 | 1157.26 | 40.05 | 1135.93 | 1385.05 |
| Baseline | 1171.30 | 1157.12 | 33.42 | 1135.43 | 1279.34 |

Candidate wins `24/40` pairs. Median change `+0.01%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
