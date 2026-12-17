# mps_qwen3_asr_swiglu_27f7827347 paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=6144, layers 0 through 7`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.0078125, 19/49152 values differ

[Raw paired samples](mps_qwen3_asr_swiglu_27f7827347.json) · source SHA-256 `983b91c21bf3e844a03880f2192fe52ab75994753304c105418cc261d1adef05`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 445.62 | 452.06 | 32.07 | 412.17 | 524.68 |
| Baseline | 577.83 | 565.49 | 74.27 | 501.50 | 760.70 |

Candidate wins `40/40` pairs. Median change `-20.06%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 311030528 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
