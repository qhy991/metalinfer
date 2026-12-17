# mps_qwen3_linear_a512146409 paired receipt

LosslessBF16 linear against PyTorch MPS F.linear.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=1024, N=151936`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.0078125, 154/1215488 values differ, all argmax IDs equal

[Raw paired samples](mps_qwen3_linear_a512146409.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2130.82 | 2144.34 | 135.90 | 1981.71 | 2494.23 |
| Baseline | 2333.52 | 2267.14 | 156.94 | 2234.48 | 2997.96 |

Candidate wins `36/40` pairs. Median change `-5.42%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 240347648 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
