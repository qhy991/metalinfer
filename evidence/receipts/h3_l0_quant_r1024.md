# h3_l0_quant_r1024 paired receipt

MetalInfer fused residual gate, AdaLN and row quantization against MetalInfer BF16 residual gate and AdaLN followed by row quantization.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=1024, W=5376, 6 slots, gate=2, shift=3, scale=4, BF16 to INT8, eps=1e-05`
- Host wall time including dispatch, temporary allocations and mx.eval over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 residuals, INT8 outputs and FP32 scales equal the two-dispatch result

[Raw paired samples](h3_l0_quant_r1024.json) · source SHA-256 `f939b4c21b9d2811cb4202b5db21386282ceee5cfb817bf5ff62f171c5427ecd`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 67.17 | 68.80 | 3.94 | 55.37 | 73.63 |
| Baseline | 82.15 | 82.71 | 4.70 | 71.20 | 89.31 |

Candidate wins `40/40` pairs. Median change `-16.82%`. Recommendation `candidate`.

Synthetic normal residual and branch. Two synthetic condition vectors go through the saved AdaLN projection and give six groups of six slots. Rows cycle through the groups. Excludes modulation projection and all remaining DiT operations.

The JSON includes the harness and checkpoint digests.
