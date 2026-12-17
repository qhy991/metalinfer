# minicpm_ocr_text_prefix_extend_p2080_shared2048 paired receipt

extend the prepared prompt prefix against rebuild the longer prefix on the same inference view.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), shared prefix=2048, suffix=32`
- Warm host wall time per call. One in-memory prefix snapshot with chunk size 2048, including cache materialization. Excludes preparation of the shared parent and subsequent decoding. 3 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All snapshot cache states, byte counts and next-token logits match

[Raw paired samples](minicpm_ocr_text_prefix_extend_p2080_shared2048.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 4157.21 | 4127.01 | 237.05 | 4031.74 | 5584.26 |
| Baseline | 42284.18 | 42227.60 | 305.93 | 42095.61 | 44111.64 |

Candidate wins `40/40` pairs. Median change `-90.23%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
