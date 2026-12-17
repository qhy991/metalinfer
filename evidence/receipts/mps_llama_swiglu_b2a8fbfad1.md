# mps_llama_swiglu_b2a8fbfad1 paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=6144, layers 0 through 7`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00390625, 10/49152 values differ

[Raw paired samples](mps_llama_swiglu_b2a8fbfad1.json) · source SHA-256 `50f04348b54605b4eaedf90e278eaeaa9c3acc976522769b215294d1bdcb4d9c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 440.23 | 442.23 | 29.09 | 408.13 | 509.35 |
| Baseline | 578.69 | 569.50 | 74.36 | 500.12 | 767.17 |

Candidate wins `40/40` pairs. Median change `-22.35%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 310760448 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
