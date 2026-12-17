# h3_l0_text_attention_r4096 paired receipt

MetalInfer split Q/K normalization and rotation against MLX RMSNorm and RoPE on each projection.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=4096, W=5120, heads=64/8, D=128, BF16, eps=1e-06, base=5000000.0`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All BF16 text-encoder operator outputs equal MLX

[Raw paired samples](h3_l0_text_attention_r4096.json) · source SHA-256 `d491d0ac0920ec3b5c8d29065526a373bcf5c91ae4df8a175c9eed9608b47e65`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2991.31 | 2975.27 | 65.74 | 2867.06 | 3132.48 |
| Baseline | 3188.57 | 3198.88 | 82.23 | 3040.54 | 3336.98 |

Candidate wins `38/40` pairs. Median change `-6.99%`. Recommendation `candidate`.

Qwen3-VL text encoder. Starts at the precomputed Q, K and V projections. Includes causal attention. Synthetic activations with one-dimensional text positions. Excludes input normalization, reusable FP32 table preparation, image processing and the rest of the encoder.

The JSON includes the harness and checkpoint digests.
