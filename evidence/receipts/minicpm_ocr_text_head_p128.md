# minicpm_ocr_text_head_p128 paired receipt

4-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248100, H=1024`
- Warm host wall time per call. Output projection and device argmax on the last precomputed hidden row. Excludes text-model evaluation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 152099344 extra bytes. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Selected IDs match full BF16 projection at prompt positions [0, 64, 127]

[Raw paired samples](minicpm_ocr_text_head_p128.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 241.60 | 241.18 | 3.77 | 236.09 | 251.64 |
| Baseline | 485.75 | 481.40 | 11.09 | 473.10 | 513.65 |

Candidate wins `40/40` pairs. Median change `-49.90%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
