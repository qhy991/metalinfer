# mps_llama_linear_5a3cae7b23 paired receipt

LosslessBF16 linear against PyTorch MPS F.linear.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=130560`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.0078125, 122/1044480 values differ, all argmax IDs equal

[Raw paired samples](mps_llama_linear_5a3cae7b23.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3513.19 | 3550.92 | 131.47 | 3359.08 | 3828.98 |
| Baseline | 4006.87 | 3877.71 | 292.31 | 3794.94 | 4843.40 |

Candidate wins `40/40` pairs. Median change `-8.43%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 413260032 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
