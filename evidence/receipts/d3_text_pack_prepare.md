# d3_text_pack_prepare paired receipt

LosslessBF16.prepare_many against individual LosslessBF16 constructors.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `61 separate BF16 projections, including SwiGLU pairs`
- Warm host wall time per call. One preparation of all 61 projections from loaded weights, including allocation and synchronization. Retains 897971456 bytes. Active MLX memory increased by up to 914505732 bytes batched and 914505732 bytes individually. Excludes model evaluation. 2 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Storage and BF16 outputs match for 61 projections, input seed 41

[Raw paired samples](d3_text_pack_prepare.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3856.43 | 3856.41 | 52.48 | 3737.65 | 3963.90 |
| Baseline | 22124.02 | 22114.69 | 203.89 | 21774.77 | 22734.35 |

Candidate wins `40/40` pairs. Median change `-82.56%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
