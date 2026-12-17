# d3_text_nucleus_p128 paired receipt

sample_topkp_gpu radix against sample_topkp_gpu full.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. MetalInfer uncapped top-p sampling on one precomputed BF16 log-probability row, including dispatch, temporary allocations and mx.eval. Excludes the forward pass, normalization and token readback. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All sorted IDs, FP32 maximum and mass, and 32 seeded tokens match the full-sort GPU sampler

[Raw paired samples](d3_text_nucleus_p128.json) · source SHA-256 `1119faa598b8b95397b1a5ec5ad981392b2dcc2b5957e2d9fdfe1e42b5a70cdf`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 124.58 | 124.48 | 3.91 | 117.83 | 135.63 |
| Baseline | 959.81 | 962.23 | 11.57 | 937.39 | 983.17 |

Candidate wins `40/40` pairs. Median change `-87.06%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
