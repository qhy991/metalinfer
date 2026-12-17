# minicpm_ocr_text_sampled_optimized_p2080_n32_shared2048 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections with a forked prefix against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), V=248100, k=20, p=0.95, T=0.6, seed 42, shared prefix=2048, suffix=32`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fork and suffix processing versus fresh prefill of all IDs, excluding preparation of the 2048-ID prefix (44703744 cache bytes), 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes preparing 898549120 extra packed bytes with peak active MLX memory increase of 915193860 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm_ocr_text_sampled_optimized_p2080_n32_shared2048.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 88473.37 | 88517.79 | 265.45 | 88048.96 | 89186.58 |
| Baseline | 173133.98 | 173299.38 | 1365.90 | 170472.17 | 175022.04 |

Candidate wins `40/40` pairs. Median change `-48.92%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
