# minicpm_ocr_text_packed_once_p32_n32 paired receipt

MLX-LM inference view with lossless BF16 projections prepared on each request against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Includes creating the view and packing 898549120 extra bytes with peak active MLX memory increase of 915193860 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm_ocr_text_packed_once_p32_n32.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 99967.26 | 100211.46 | 9546.11 | 90031.46 | 110493.67 |
| Baseline | 108471.97 | 108554.60 | 1986.70 | 105964.79 | 112004.46 |

Candidate wins `20/40` pairs. Median change `-7.69%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
