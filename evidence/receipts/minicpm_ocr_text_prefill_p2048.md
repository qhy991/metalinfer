# minicpm_ocr_text_prefill_p2048 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One fresh prompt cache, model dispatch and mx.eval of all cache states. Excludes the unused final logits and cache clearing. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All prompt logits and all cache tensors equal

[Raw paired samples](minicpm_ocr_text_prefill_p2048.json) · source SHA-256 `f0a587281958c8b4f17df6f13cd45d68ecb42e92417bde870b8b09563d9d2d1f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 37991.73 | 37975.52 | 112.06 | 37826.33 | 38282.71 |
| Baseline | 42202.86 | 42198.40 | 97.97 | 42015.29 | 42467.42 |

Candidate wins `40/40` pairs. Median change `-10.01%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
