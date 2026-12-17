# minicpm_ocr_text_generate_p2048_n32 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm_ocr_text_generate_p2048_n32.json) · source SHA-256 `f0a587281958c8b4f17df6f13cd45d68ecb42e92417bde870b8b09563d9d2d1f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 136197.70 | 136284.58 | 619.80 | 135032.96 | 137600.00 |
| Baseline | 156661.06 | 156719.44 | 674.42 | 155159.67 | 157840.17 |

Candidate wins `40/40` pairs. Median change `-13.04%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
