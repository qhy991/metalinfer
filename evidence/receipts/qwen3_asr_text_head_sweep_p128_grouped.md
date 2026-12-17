# qwen3_asr_text_head_sweep_p128_grouped paired receipt

5-bit screening and exact BF16 winner with screening columns grouped by standard deviation against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=151936, H=2048`
- Warm host wall time per call. One sweep of eight independent single-vector projections with device argmax on precomputed hidden rows. Excludes text-model evaluation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 224527872 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All selected IDs match full BF16 projection at positions [0, 18, 36, 54, 72, 90, 108, 127]

[Raw paired samples](qwen3_asr_text_head_sweep_p128_grouped.json) · source SHA-256 `d38b1552c996ab3598ddac5400cad637c9008f9f9661a366c84417f21affcd2b`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2386.14 | 2359.90 | 76.66 | 2257.34 | 2582.07 |
| Baseline | 4499.37 | 4446.29 | 223.21 | 4050.74 | 5316.32 |

Candidate wins `40/40` pairs. Median change `-46.92%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
