# d3_text_gdn_gates_p1 paired receipt

gdn_decode_step with inline gate projections against MLX A/B projections and gdn_decode_step.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. 18 independent GDN layers from precomputed QKV and Z and 32-token histories. Includes A/B projections and the decode step. Excludes the final projection. 8 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 18 outputs, convolution histories and FP32 states equal

[Raw paired samples](d3_text_gdn_gates_p1.json) · source SHA-256 `84cd43f23ed6fe9aea528dd44a895ceca56f93211a5c79e6d1be55d117218c19`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 222.41 | 221.93 | 4.86 | 212.27 | 234.52 |
| Baseline | 335.29 | 333.03 | 9.01 | 319.75 | 357.90 |

Candidate wins `40/40` pairs. Median change `-33.36%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
