# h3_l0_text_mlp_tiles_r2048 paired receipt

mpp_swiglu_gemm against MetalInfer MPP, one input row tile per stripe.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=2048, W=5120, FFN=25600, BF16, eps=1e-06`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 activations match MLX-LM

[Raw paired samples](h3_l0_text_mlp_tiles_r2048.json) · source SHA-256 `588ee2348a1d39ca15f2652830890e008363a7f0f6b827f0dcd4f08ce700c1ce`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 11017.09 | 11111.11 | 502.12 | 9388.65 | 11739.90 |
| Baseline | 15026.28 | 15715.10 | 1698.85 | 10759.83 | 16875.38 |

Candidate wins `37/40` pairs. Median change `-29.30%`. Recommendation `candidate`.

Qwen3-VL text encoder. Gate and up projections with a SwiGLU activation. Excludes the down projection. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
