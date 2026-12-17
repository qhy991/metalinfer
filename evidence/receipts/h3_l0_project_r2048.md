# h3_l0_project_r2048 paired receipt

MetalInfer H3 QKV SIMD with MLX norm boundaries against compiled MLX split, weighted RMSNorm and half-split rotation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=2048, K=5376, H=56, D=128, BF16, contiguous Q/K/V, eps=1e-05`
- Host wall time including dispatch, temporary allocations and mx.eval over 3 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All Q, K and V elements equal to compiled MLX

[Raw paired samples](h3_l0_project_r2048.json) · source SHA-256 `f939b4c21b9d2811cb4202b5db21386282ceee5cfb817bf5ff62f171c5427ecd`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 4681.60 | 4735.56 | 134.20 | 4305.57 | 4857.35 |
| Baseline | 5624.84 | 5667.17 | 141.51 | 5248.25 | 5827.79 |

Candidate wins `40/40` pairs. Median change `-16.44%`. Recommendation `candidate`.

Includes the QKV projection in both arms. Synthetic normal inputs use the layer's first RMSNorm. The position table repeats the checkpoint's frequencies in four bands. Input preparation, output projection and all other DiT operations are excluded.

The JSON includes the harness and checkpoint digests.
