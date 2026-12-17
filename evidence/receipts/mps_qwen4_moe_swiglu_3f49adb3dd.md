# mps_qwen4_moe_swiglu_3f49adb3dd paired receipt

LosslessBF16 swiglu against PyTorch MPS F.linear twice with F.silu and multiply.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, PyTorch MPS `2.15.0`
- Shape `8 individual BF16 vectors, K=2048, N=512, layers 0 through 7`
- Host wall time including dispatch, temporary allocations and torch.mps.synchronize over 8 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.0009765625, 2/4096 values differ

[Raw paired samples](mps_qwen4_moe_swiglu_3f49adb3dd.json) · source SHA-256 `a0d416dc21499f5b8a4360c4d17120bc30762b4aa5edafacc8e8eb87da152fd7`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 102.48 | 100.58 | 4.82 | 96.71 | 115.39 |
| Baseline | 137.38 | 135.94 | 4.18 | 132.54 | 148.17 |

Candidate wins `40/40` pairs. Median change `-26.01%`. Recommendation `candidate`.

One sweep of eight independent synthetic normal inputs on PyTorch MPS. Excludes loading and preparation of 26086400 extra bytes. FP32 accumulation order can change BF16 rounding.

The JSON includes the harness and checkpoint digests.
