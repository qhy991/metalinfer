# minicpm5_2b_shared_prepare paired receipt

LosslessBF16.prepare_many with shared source matrices against LosslessBF16.prepare_many with independent raw groups.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `43 separate BF16 projections, including SwiGLU pairs`
- Warm host wall time per call. One preparation of all 43 projections from loaded weights, including allocation and synchronization. Candidate retains 1996873728 additional bytes, baseline 2045292544. Peak active MLX memory increased by 1996881920 and 2062352388 bytes respectively. Excludes original weights and model evaluation. 2 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- BF16 outputs match for 43 projections, input seed 41

[Raw paired samples](minicpm5_2b_shared_prepare.json) · source SHA-256 `a66af1c415359af2d6e436ccac4a551652e8a85c841bee84fc90326714f917d4`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 4857.57 | 4855.08 | 97.77 | 4649.52 | 5108.46 |
| Baseline | 8122.40 | 8189.73 | 431.21 | 6962.27 | 9459.10 |

Candidate wins `40/40` pairs. Median change `-40.72%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
