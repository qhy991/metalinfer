# mps_qwen3_5_swiglu_d960e5e00b paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=1024, N=3584, one set of weights`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00012207031, 8/28672 values differ

[Raw paired samples](mps_qwen3_5_swiglu_d960e5e00b.json) · source SHA-256 `83978a2edfd04e58fd24cfbe4b015ac39886c2461117768948c0bb4def7060b9`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 104.29 | 103.74 | 2.44 | 101.38 | 117.30 |
| Baseline | 153.38 | 152.65 | 2.57 | 150.33 | 162.29 |

Candidate wins `40/40` pairs. Median change `-32.04%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 11330560 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
