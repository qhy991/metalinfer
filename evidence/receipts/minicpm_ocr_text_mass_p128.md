# minicpm_ocr_text_mass_p128 paired receipt

sample_topkp_gpu parallel against sample_topkp_gpu fused.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248100, F32 logits, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. MetalInfer sampling on one precomputed final FP32 logit vector, including dispatch, temporary allocations and mx.eval. Excludes model inference, the cast and token readback. 8 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Stable top 20 and all 32 seeded IDs agree with full sort and host sampling

[Raw paired samples](minicpm_ocr_text_mass_p128.json) · source SHA-256 `8187deb7dc2da202e3a91c0f262721dc6d4a54141a78e301af253fabf92f4838`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 37.63 | 37.50 | 1.09 | 34.50 | 39.93 |
| Baseline | 69.79 | 69.88 | 1.27 | 64.21 | 73.17 |

Candidate wins `40/40` pairs. Median change `-46.33%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
