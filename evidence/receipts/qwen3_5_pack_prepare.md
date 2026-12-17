# qwen3_5_pack_prepare paired receipt

LosslessBF16.prepare_many against individual LosslessBF16 constructors.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `61 separate BF16 projections, including SwiGLU pairs`
- Warm host wall time per call. One preparation of all 61 projections from loaded weights, including allocation and synchronization. Retains 898110976 bytes. Active MLX memory increased by up to 914702340 bytes batched and 914702340 bytes individually. Excludes model evaluation. 2 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Storage and BF16 outputs match for 61 projections, input seed 41

[Raw paired samples](qwen3_5_pack_prepare.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3846.24 | 3840.41 | 74.76 | 3700.04 | 4093.79 |
| Baseline | 22096.10 | 22080.17 | 171.01 | 21743.83 | 22749.27 |

Candidate wins `40/40` pairs. Median change `-82.61%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
