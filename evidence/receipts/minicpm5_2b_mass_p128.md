# minicpm5_2b_mass_p128 paired receipt

sample_topkp_gpu parallel against sample_topkp_gpu fused.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=130560, F32 logits, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. MetalInfer sampling on one precomputed final FP32 logit vector, including dispatch, temporary allocations and mx.eval. Excludes model inference, the cast and token readback. 8 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Stable top 20 and all 32 seeded IDs agree with full sort and host sampling

[Raw paired samples](minicpm5_2b_mass_p128.json) · source SHA-256 `a45950a4735e053d9d3d2bcb308b61efd3038040177b3aae1cd40658dbc46dab`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 36.63 | 36.55 | 1.11 | 33.58 | 39.14 |
| Baseline | 54.91 | 54.78 | 1.44 | 52.97 | 61.21 |

Candidate wins `40/40` pairs. Median change `-33.28%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
