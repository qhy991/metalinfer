# qwen3_asr_text_pack_prepare paired receipt

LosslessBF16.prepare_many against individual LosslessBF16 constructors.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `29 separate BF16 projections, including SwiGLU pairs`
- Warm host wall time per call. One preparation of all 29 projections from loaded weights, including allocation and synchronization. Retains 1569067008 bytes. Active MLX memory increased by up to 1599815712 bytes batched and 1588805636 bytes individually. Excludes model evaluation. 2 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Storage and BF16 outputs match for 29 projections, input seed 41

[Raw paired samples](qwen3_asr_text_pack_prepare.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 5180.12 | 5174.02 | 47.91 | 5101.23 | 5324.35 |
| Baseline | 15106.75 | 15069.05 | 232.61 | 14730.94 | 15559.98 |

Candidate wins `40/40` pairs. Median change `-65.66%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
