# qwen4_all40_r32_hyper paired receipt

compiled MetalInfer hyper against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=32, input width=8192, BF16, four-stream attention hyper-connection read with injection gates and mix`
- Host wall time including dispatch, temporary allocations and mx.eval over 6 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r32_hyper.json) · source SHA-256 `58a10c6e4470555f5ed2722d1cff439b8756d7657f497706f59fbfb0e8d4ce3a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1033.05 | 1024.92 | 40.89 | 984.23 | 1139.04 |
| Baseline | 1269.38 | 1248.16 | 51.72 | 1216.06 | 1395.31 |

Candidate wins `40/40` pairs. Median change `-17.88%`. Recommendation `candidate`.

One sweep of four-stream attention hyper-connection read with injection gates and mix. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
