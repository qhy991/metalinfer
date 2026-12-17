# mps_qwen3_5_swiglu_c24497afab paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=1024, N=3584, layers 0 through 7`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 1.5258789e-05, 6/28672 values differ

[Raw paired samples](mps_qwen3_5_swiglu_c24497afab.json) · source SHA-256 `983b91c21bf3e844a03880f2192fe52ab75994753304c105418cc261d1adef05`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 137.77 | 137.59 | 11.89 | 122.70 | 176.92 |
| Baseline | 208.00 | 207.42 | 2.99 | 203.86 | 217.03 |

Candidate wins `40/40` pairs. Median change `-33.67%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 90673920 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
