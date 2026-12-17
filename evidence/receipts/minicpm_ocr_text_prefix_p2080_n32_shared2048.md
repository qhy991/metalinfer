# minicpm_ocr_text_prefix_p2080_n32_shared2048 paired receipt

MLX-LM inference view, forked MetalInfer prefix against same MLX-LM inference view, fresh prompt cache.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), shared prefix=2048, suffix=32, greedy`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fork and suffix processing versus fresh prefill of all IDs, excluding preparation of the 2048-ID prefix (44703744 cache bytes), 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm_ocr_text_prefix_p2080_n32_shared2048.json) · source SHA-256 `58a10c6e4470555f5ed2722d1cff439b8756d7657f497706f59fbfb0e8d4ce3a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 95017.65 | 94949.10 | 579.65 | 94116.54 | 97339.88 |
| Baseline | 137146.21 | 137223.58 | 613.48 | 136129.38 | 138809.67 |

Candidate wins `40/40` pairs. Median change `-30.81%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs MiniCPM-OCR text backbone without image encoding or the merger.

The JSON includes the harness and checkpoint digests.
