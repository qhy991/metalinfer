# qwen3_asr_text_shared_prepare paired receipt

LosslessBF16.prepare_many with shared source matrices against LosslessBF16.prepare_many with independent raw groups.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `29 separate BF16 projections, including SwiGLU pairs`
- Warm host wall time per call. One preparation of all 29 projections from loaded weights, including allocation and synchronization. Candidate retains 1531648000 additional bytes, baseline 1569067008. Peak active MLX memory increased by 1531658240 and 1599815712 bytes respectively. Excludes original weights and model evaluation. 2 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- BF16 outputs match for 29 projections, input seed 41

[Raw paired samples](qwen3_asr_text_shared_prepare.json) · source SHA-256 `a66af1c415359af2d6e436ccac4a551652e8a85c841bee84fc90326714f917d4`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3651.97 | 3621.41 | 118.29 | 3544.77 | 4168.85 |
| Baseline | 5342.44 | 5280.57 | 227.73 | 5150.00 | 6432.79 |

Candidate wins `40/40` pairs. Median change `-31.42%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
