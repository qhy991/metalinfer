# d3_text_shared_prepare paired receipt

LosslessBF16.prepare_many with shared source matrices against LosslessBF16.prepare_many with independent raw groups.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `61 separate BF16 projections, including SwiGLU pairs`
- Warm host wall time per call. One preparation of all 61 projections from loaded weights, including allocation and synchronization. Candidate retains 876695552 additional bytes, baseline 897971456. Peak active MLX memory increased by 876904448 and 914505732 bytes respectively. Excludes original weights and model evaluation. 2 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- BF16 outputs match for 61 projections, input seed 41

[Raw paired samples](d3_text_shared_prepare.json) · source SHA-256 `a66af1c415359af2d6e436ccac4a551652e8a85c841bee84fc90326714f917d4`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2443.78 | 2432.80 | 63.69 | 2355.58 | 2647.42 |
| Baseline | 5034.49 | 5006.43 | 129.09 | 4819.77 | 5374.25 |

Candidate wins `40/40` pairs. Median change `-51.41%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
