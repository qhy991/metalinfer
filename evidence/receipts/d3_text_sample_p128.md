# d3_text_sample_p128 paired receipt

sample_topkp_gpu fused against sample_topkp_gpu full.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, F32 logits, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. MetalInfer sampling on one precomputed final FP32 logit vector, including dispatch, temporary allocations and mx.eval. Excludes model inference, the cast and token readback. 8 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Stable top 20 and all 32 seeded IDs agree with full sort and host sampling

[Raw paired samples](d3_text_sample_p128.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 74.64 | 74.40 | 2.65 | 68.86 | 81.42 |
| Baseline | 526.49 | 526.21 | 6.00 | 517.85 | 550.30 |

Candidate wins `40/40` pairs. Median change `-85.86%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
