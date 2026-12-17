# h3_l0_attention_r2048 paired receipt

MetalInfer H3 QKV SIMD with MLX norm boundaries against compiled MLX split, weighted RMSNorm and half-split rotation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=2048, K=5376, H=56, D=128, BF16, contiguous Q/K/V, eps=1e-05`
- Host wall time including dispatch, temporary allocations and mx.eval over 3 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Every unmasked BF16 attention output equals compiled MLX plus SDPA

[Raw paired samples](h3_l0_attention_r2048.json) · source SHA-256 `f939b4c21b9d2811cb4202b5db21386282ceee5cfb817bf5ff62f171c5427ecd`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1441.07 | 1440.66 | 42.97 | 1364.26 | 1551.08 |
| Baseline | 2446.76 | 2447.08 | 35.22 | 2367.90 | 2529.74 |

Candidate wins `40/40` pairs. Median change `-41.13%`. Recommendation `candidate`.

Starts at the precomputed QKV tensor and excludes the projection. Includes unmasked scaled dot product attention after QKV preparation. Synthetic normal inputs use the layer's first RMSNorm. The position table repeats the checkpoint's frequencies in four bands. Input preparation, output projection and all other DiT operations are excluded.

The JSON includes the harness and checkpoint digests.
