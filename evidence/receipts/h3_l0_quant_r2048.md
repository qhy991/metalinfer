# h3_l0_quant_r2048 paired receipt

MetalInfer fused residual gate, AdaLN and row quantization against MetalInfer BF16 residual gate and AdaLN followed by row quantization.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=2048, W=5376, 6 slots, gate=2, shift=3, scale=4, BF16 to INT8, eps=1e-05`
- Host wall time including dispatch, temporary allocations and mx.eval over 16 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 residuals, INT8 outputs and FP32 scales equal the two-dispatch result

[Raw paired samples](h3_l0_quant_r2048.json) · source SHA-256 `ab8a44b5958eea727fc6e6aa6daa0c16dfb88ecb1c359eb5b5677bda083f6971`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 130.85 | 133.49 | 12.39 | 106.86 | 154.80 |
| Baseline | 171.07 | 171.51 | 11.43 | 151.36 | 195.83 |

Candidate wins `40/40` pairs. Median change `-22.17%`. Recommendation `candidate`.

Synthetic normal residual and branch. Two synthetic condition vectors go through the saved AdaLN projection and give six groups of six slots. Rows cycle through the groups. Excludes modulation projection and all remaining DiT operations.

The JSON includes the harness and checkpoint digests.
