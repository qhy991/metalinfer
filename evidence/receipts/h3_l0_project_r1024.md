# h3_l0_project_r1024 paired receipt

MetalInfer H3 QKV SIMD with MLX norm boundaries against compiled MLX split, weighted RMSNorm and half-split rotation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=1024, K=5376, H=56, D=128, BF16, contiguous Q/K/V, eps=1e-05`
- Host wall time including dispatch, temporary allocations and mx.eval over 6 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All Q, K and V elements equal to compiled MLX

[Raw paired samples](h3_l0_project_r1024.json) · source SHA-256 `84b241b3a1d6b210d4c84b67e09a6d4ea8853485a5a32415a91c2a140b7f50d8`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2306.26 | 2305.29 | 59.19 | 2198.42 | 2464.45 |
| Baseline | 2676.74 | 2676.95 | 31.81 | 2626.35 | 2739.53 |

Candidate wins `40/40` pairs. Median change `-13.88%`. Recommendation `candidate`.

Includes the QKV projection in both arms. Synthetic normal inputs use the layer's first RMSNorm. The position table repeats the checkpoint's frequencies in four bands. Input preparation, attention and all other DiT operations are excluded.

The JSON includes the harness and checkpoint digests.
