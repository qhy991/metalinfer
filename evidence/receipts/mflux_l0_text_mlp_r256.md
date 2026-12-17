# mflux_l0_text_mlp_r256 paired receipt

mpp_swiglu_gemm against MLX gate and up projections with MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=256, W=4096, FFN=12288, BF16, eps=1e-06`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 activations match MLX-LM

[Raw paired samples](mflux_l0_text_mlp_r256.json) · source SHA-256 `588ee2348a1d39ca15f2652830890e008363a7f0f6b827f0dcd4f08ce700c1ce`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 628.02 | 624.19 | 19.61 | 603.98 | 708.22 |
| Baseline | 599.85 | 595.57 | 25.05 | 566.95 | 713.98 |

Candidate wins `4/40` pairs. Median change `+4.81%`. Recommendation `inconclusive`.

MFLUX text weights without a config. RMS epsilon 1e-6 and causal masking are probe settings, not inferred model attributes. Gate and up projections with a SwiGLU activation. Excludes the down projection. Synthetic input. Excludes input normalization, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
