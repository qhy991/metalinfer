# mps_qwen3_5_linear_596e47be88 paired receipt

LosslessBF16 linear against PyTorch MPS F.linear.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=1024, N=248320`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.0078125, 221/1986560 values differ, all argmax IDs equal

[Raw paired samples](mps_qwen3_5_linear_596e47be88.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3221.96 | 3257.26 | 136.34 | 3049.10 | 3483.83 |
| Baseline | 3766.59 | 3667.41 | 257.46 | 3588.83 | 4645.94 |

Candidate wins `40/40` pairs. Median change `-11.18%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 392732160 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
