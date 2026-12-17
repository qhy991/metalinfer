# minicpm5_moe_l14_r8_bf16_independent_direct paired receipt

MetalInfer bf16 projections and SwiGLU, direct against MLX gather_mm on BF16 and compiled SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=8, E=160, active=91, top_k=16, K=2048, H=512, BF16 weights, synthetic router scores, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All SwiGLU activations and down projections exactly equal BF16 gather_mm in 1 layer(s)

[Raw paired samples](minicpm5_moe_l14_r8_bf16_independent_direct.json) · source SHA-256 `f939b4c21b9d2811cb4202b5db21386282ceee5cfb817bf5ff62f171c5427ecd`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 691.97 | 690.88 | 52.17 | 604.82 | 862.45 |
| Baseline | 702.88 | 700.06 | 58.27 | 594.45 | 826.77 |

Candidate wins `24/40` pairs. Median change `-1.31%`. Recommendation `inconclusive`.

Independent expert projections on a synthetic BF16 input. The input rows and router scores are synthetic. Selected BF16 weights come from the local shard. Both arms include gate, up, SwiGLU and down. Shared routing includes slot construction. Excludes expert selection, shared experts, weighting, combination and all other model work.

The JSON includes the harness and checkpoint digests.
