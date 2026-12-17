# qwen3_asr_text_head_step_p129_grouped paired receipt

5-bit screening and exact BF16 winner with screening columns grouped by standard deviation against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=129, BF16, synthetic token IDs arange(L), V=151936, H=2048`
- Warm host wall time per call. One incremental forward on the same inference view, including a fork of a 128-token cache, output projection and device argmax. Excludes prefix creation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 224527872 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Greedy token and all post-step cache tensors match

[Raw paired samples](qwen3_asr_text_head_step_p129_grouped.json) · source SHA-256 `d38b1552c996ab3598ddac5400cad637c9008f9f9661a366c84417f21affcd2b`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2715.84 | 2670.02 | 132.85 | 2506.67 | 2963.51 |
| Baseline | 3038.60 | 3029.43 | 165.33 | 2811.77 | 3472.80 |

Candidate wins `40/40` pairs. Median change `-11.86%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
