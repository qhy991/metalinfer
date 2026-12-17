# mps_qwen3_swiglu_b2a8fbfad1 paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=1024, N=3072, layers 0 through 7`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00048828125, 4/24576 values differ

[Raw paired samples](mps_qwen3_swiglu_b2a8fbfad1.json) · source SHA-256 `983b91c21bf3e844a03880f2192fe52ab75994753304c105418cc261d1adef05`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 123.70 | 123.76 | 3.89 | 116.15 | 130.52 |
| Baseline | 182.63 | 181.79 | 5.61 | 172.90 | 202.81 |

Candidate wins `40/40` pairs. Median change `-31.92%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 77752832 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
