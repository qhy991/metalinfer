# qwen3_5_q4g64_gdn_gates_p1 paired receipt

gdn_decode_step with inline gate projections against MLX A/B projections and gdn_decode_step.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L)`
- Warm host wall time per call. 24 independent GDN layers from precomputed QKV and Z and 32-token histories. Includes A/B projections and the decode step. Excludes the final projection. 8 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 24 outputs, convolution histories and FP32 states equal

[Raw paired samples](qwen3_5_q4g64_gdn_gates_p1.json) · source SHA-256 `84cd43f23ed6fe9aea528dd44a895ceca56f93211a5c79e6d1be55d117218c19`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 348.98 | 352.56 | 18.93 | 310.80 | 409.42 |
| Baseline | 451.95 | 448.85 | 18.17 | 415.17 | 510.33 |

Candidate wins `40/40` pairs. Median change `-21.45%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
