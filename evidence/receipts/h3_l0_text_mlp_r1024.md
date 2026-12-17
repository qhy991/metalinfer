# h3_l0_text_mlp_r1024 paired receipt

mpp_swiglu_gemm against MLX gate and up projections with MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=1024, W=5120, FFN=25600, BF16, eps=1e-06`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 activations match MLX-LM

[Raw paired samples](h3_l0_text_mlp_r1024.json) · source SHA-256 `588ee2348a1d39ca15f2652830890e008363a7f0f6b827f0dcd4f08ce700c1ce`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 5684.06 | 5827.28 | 335.59 | 4874.98 | 6177.00 |
| Baseline | 5426.25 | 5477.83 | 176.86 | 4946.19 | 5684.12 |

Candidate wins `8/40` pairs. Median change `+6.38%`. Recommendation `baseline`.

Qwen3-VL text encoder. Gate and up projections with a SwiGLU activation. Excludes the down projection. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
