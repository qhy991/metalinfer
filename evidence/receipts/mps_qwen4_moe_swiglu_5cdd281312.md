# mps_qwen4_moe_swiglu_5cdd281312 paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=512, one set of weights`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 32 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00048828125, 2/4096 values differ

[Raw paired samples](mps_qwen4_moe_swiglu_5cdd281312.json) · source SHA-256 `83978a2edfd04e58fd24cfbe4b015ac39886c2461117768948c0bb4def7060b9`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 84.40 | 84.22 | 1.29 | 82.58 | 87.93 |
| Baseline | 122.74 | 122.58 | 2.52 | 119.01 | 128.18 |

Candidate wins `40/40` pairs. Median change `-31.30%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 3255552 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
