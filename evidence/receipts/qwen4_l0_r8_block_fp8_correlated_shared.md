# qwen4_l0_r8_block_fp8_correlated_shared paired receipt

MetalInfer block_fp8 projections and SwiGLU, shared against MLX gather_mm on pre-expanded BF16 and compiled SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=8, E=256, active=11, top_k=8, K=2048, H=512, E4M3 weights, FP32 scales per 128x128 tile, correlated`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All SwiGLU activations and down projections exactly equal BF16 gather_mm in 1 layer(s)

[Raw paired samples](qwen4_l0_r8_block_fp8_correlated_shared.json) · source SHA-256 `f939b4c21b9d2811cb4202b5db21386282ceee5cfb817bf5ff62f171c5427ecd`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 106.12 | 105.07 | 3.92 | 97.56 | 117.92 |
| Baseline | 171.31 | 173.29 | 7.58 | 154.66 | 188.55 |

Candidate wins `40/40` pairs. Median change `-39.37%`. Recommendation `candidate`.

Independent expert projections on a synthetic BF16 input. The baseline expands selected weights to BF16 before timing. Both arms include gate, up, SwiGLU and down. Shared routing includes slot construction. Excludes expert selection, shared experts, weighting, combination and all other model work.

The JSON includes the harness and checkpoint digests.
