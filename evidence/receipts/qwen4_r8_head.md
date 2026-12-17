# qwen4_r8_head paired receipt

5-bit screening and exact BF16 argmax against MLX BF16 matvec and argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `8 independent BF16 rows, V=248320, H=2048`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All 8 projections match MLX elementwise

[Raw paired samples](qwen4_r8_head.json) · source SHA-256 `8912e85e011245dadb458f2ddc1af70c18521fbbe0d56d14af8604d04665b32a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3438.57 | 3425.21 | 84.11 | 3330.56 | 3675.92 |
| Baseline | 7471.06 | 7461.54 | 309.51 | 6947.44 | 8708.24 |

Candidate wins `40/40` pairs. Median change `-54.10%`. Recommendation `candidate`.

One sweep of independent synthetic normal inputs at the output projection. One greedy ID per input, excluding 366782464 bytes of prepared buffers.

The JSON includes the harness and checkpoint digests.
