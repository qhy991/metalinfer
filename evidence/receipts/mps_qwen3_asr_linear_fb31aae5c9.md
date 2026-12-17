# mps_qwen3_asr_linear_fb31aae5c9 paired receipt

LosslessBF16 linear against PyTorch MPS F.linear.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=151936`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.015625, 182/1215488 values differ, all argmax IDs equal

[Raw paired samples](mps_qwen3_asr_linear_fb31aae5c9.json) · source SHA-256 `983b91c21bf3e844a03880f2192fe52ab75994753304c105418cc261d1adef05`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3988.59 | 4022.95 | 102.74 | 3848.33 | 4196.83 |
| Baseline | 4565.94 | 4485.47 | 230.02 | 4403.54 | 5378.73 |

Candidate wins `40/40` pairs. Median change `-10.31%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 480353280 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
