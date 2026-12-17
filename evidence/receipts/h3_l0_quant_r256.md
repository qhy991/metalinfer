# h3_l0_quant_r256 paired receipt

MetalInfer fused residual gate, AdaLN and row quantization against MetalInfer BF16 residual gate and AdaLN followed by row quantization.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=256, W=5376, 6 slots, gate=2, shift=3, scale=4, BF16 to INT8, eps=1e-05`
- Host wall time including dispatch, temporary allocations and mx.eval over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 residuals, INT8 outputs and FP32 scales equal the two-dispatch result

[Raw paired samples](h3_l0_quant_r256.json) · source SHA-256 `ab8a44b5958eea727fc6e6aa6daa0c16dfb88ecb1c359eb5b5677bda083f6971`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 30.48 | 30.45 | 1.27 | 28.69 | 33.16 |
| Baseline | 30.22 | 30.05 | 1.62 | 24.15 | 32.97 |

Candidate wins `22/40` pairs. Median change `+1.34%`. Recommendation `inconclusive`.

Synthetic normal residual and branch. Two synthetic condition vectors go through the saved AdaLN projection and give six groups of six slots. Rows cycle through the groups. Excludes modulation projection and all remaining DiT operations.

The JSON includes the harness and checkpoint digests.
