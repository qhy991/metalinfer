# mps_lfm3_vl_swiglu_b7c7e9fa05 paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=7680`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00048828125, 16/61440 values differ

[Raw paired samples](mps_lfm3_vl_swiglu_b7c7e9fa05.json) · source SHA-256 `983b91c21bf3e844a03880f2192fe52ab75994753304c105418cc261d1adef05`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 329.01 | 328.68 | 2.02 | 326.34 | 334.49 |
| Baseline | 309.34 | 308.87 | 2.74 | 305.52 | 316.95 |

Candidate wins `0/40` pairs. Median change `+6.41%`. Recommendation `baseline`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 48539648 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
