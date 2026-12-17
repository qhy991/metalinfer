# minicpm_ocr_text_packed_logits_p128 paired receipt

LosslessBF16 against MLX BF16 matvec.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248100, H=1024`
- Warm host wall time per call. Full BF16 logits from one precomputed hidden row, including dispatch and mx.eval. Excludes packing 393260416 extra bytes with peak active MLX memory increase of 425218052 bytes. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All BF16 logits match the raw projection at prompt positions [0, 64, 127]

[Raw paired samples](minicpm_ocr_text_packed_logits_p128.json) · source SHA-256 `2ed7c6b37bb3c52fc24a7889d24b1bed114dfb6bddccc5f2d6b13121e48d6150`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 409.82 | 409.69 | 5.74 | 400.16 | 426.48 |
| Baseline | 477.51 | 477.30 | 2.46 | 472.84 | 483.78 |

Candidate wins `40/40` pairs. Median change `-14.17%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
