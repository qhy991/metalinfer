# qwen4_r8_packed_logits paired receipt

LosslessBF16 against MLX BF16 matvec.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `8 independent BF16 rows, V=248320, H=2048`
- Host wall time including dispatch, temporary allocations and mx.eval over 4 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All 8 projections match MLX elementwise

[Raw paired samples](qwen4_r8_packed_logits.json) · source SHA-256 `01a6336ea7a43285f0b42d8a67174a7f89652bca121afa812602ee7e7eab06a2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 5771.77 | 5764.32 | 76.98 | 5659.22 | 5969.90 |
| Baseline | 7378.74 | 7360.78 | 223.66 | 7010.69 | 7916.40 |

Candidate wins `40/40` pairs. Median change `-21.69%`. Recommendation `candidate`.

One sweep of independent synthetic normal inputs at the output projection. All logits, excluding 785860096 bytes of prepared weights. Peak additional active MLX memory was 849600516 bytes.

The JSON includes the harness and checkpoint digests.
