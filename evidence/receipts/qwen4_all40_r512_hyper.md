# qwen4_all40_r512_hyper paired receipt

compiled MetalInfer hyper against compiled MLX primitives.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent layers, R=512, input width=8192, BF16, four-stream attention hyper-connection read with injection gates and mix`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs equal stock MLX elementwise

[Raw paired samples](qwen4_all40_r512_hyper.json) · source SHA-256 `58a10c6e4470555f5ed2722d1cff439b8756d7657f497706f59fbfb0e8d4ce3a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3859.47 | 3847.32 | 47.40 | 3772.69 | 3975.67 |
| Baseline | 8263.56 | 8262.96 | 50.07 | 8170.67 | 8382.65 |

Candidate wins `40/40` pairs. Median change `-53.44%`. Recommendation `candidate`.

One sweep of four-stream attention hyper-connection read with injection gates and mix. The same synthetic input is used at each layer.

The JSON includes the harness and checkpoint digests.
