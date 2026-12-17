# qwen3_5_nucleus_p128 paired receipt

sample_topkp_gpu radix against sample_topkp_gpu full.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. MetalInfer uncapped top-p sampling on one precomputed BF16 log-probability row, including dispatch, temporary allocations and mx.eval. Excludes the forward pass, normalization and token readback. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All sorted IDs, FP32 maximum and mass, and 32 seeded tokens match the full-sort GPU sampler

[Raw paired samples](qwen3_5_nucleus_p128.json) · source SHA-256 `ea481a7fd42a91587ad1fe7d93c80312dc0872b2a3ce9974076a3ca8ffe10721`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 149.31 | 148.02 | 10.99 | 129.05 | 167.19 |
| Baseline | 483.80 | 486.22 | 11.73 | 459.19 | 507.26 |

Candidate wins `40/40` pairs. Median change `-69.56%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
