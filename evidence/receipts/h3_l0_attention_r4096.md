# h3_l0_attention_r4096 paired receipt

MetalInfer H3 QKV SIMD with MLX norm boundaries against compiled MLX split, weighted RMSNorm and half-split rotation.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=4096, K=5376, H=56, D=128, BF16, contiguous Q/K/V, eps=1e-05`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Every unmasked BF16 attention output equals compiled MLX plus SDPA

[Raw paired samples](h3_l0_attention_r4096.json) · source SHA-256 `84b241b3a1d6b210d4c84b67e09a6d4ea8853485a5a32415a91c2a140b7f50d8`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 5209.98 | 5173.46 | 114.00 | 5028.23 | 5517.67 |
| Baseline | 7664.05 | 7622.56 | 166.41 | 7413.58 | 8066.79 |

Candidate wins `40/40` pairs. Median change `-32.13%`. Recommendation `candidate`.

Starts at the precomputed QKV tensor and excludes the projection. Includes unmasked scaled dot product attention after QKV preparation. Synthetic normal inputs use the layer's first RMSNorm. The position table repeats the checkpoint's frequencies in four bands. Input preparation, output projection and all other DiT operations are excluded.

The JSON includes the harness and checkpoint digests.
