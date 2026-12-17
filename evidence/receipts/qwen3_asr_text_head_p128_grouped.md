# qwen3_asr_text_head_p128_grouped paired receipt

5-bit screening and exact BF16 winner with screening columns grouped by standard deviation against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=151936, H=2048`
- Warm host wall time per call. Output projection and device argmax on the last precomputed hidden row. Excludes text-model evaluation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 224527872 extra bytes. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Selected IDs match full BF16 projection at prompt positions [0, 64, 127]

[Raw paired samples](qwen3_asr_text_head_p128_grouped.json) · source SHA-256 `d38b1552c996ab3598ddac5400cad637c9008f9f9661a366c84417f21affcd2b`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 294.03 | 292.79 | 6.92 | 280.15 | 317.13 |
| Baseline | 592.40 | 592.73 | 18.21 | 567.73 | 643.75 |

Candidate wins `40/40` pairs. Median change `-50.60%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
