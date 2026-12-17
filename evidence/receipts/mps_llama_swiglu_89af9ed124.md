# mps_llama_swiglu_89af9ed124 paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=6144`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.001953125, 11/49152 values differ

[Raw paired samples](mps_llama_swiglu_89af9ed124.json) · source SHA-256 `983b91c21bf3e844a03880f2192fe52ab75994753304c105418cc261d1adef05`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 275.79 | 274.72 | 5.08 | 270.88 | 300.53 |
| Baseline | 270.16 | 267.72 | 7.80 | 262.39 | 306.80 |

Candidate wins `7/40` pairs. Median change `+2.61%`. Recommendation `inconclusive`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 38855424 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
