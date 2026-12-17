# qwen3_asr_text_head_step_p129 paired receipt

5-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=129, BF16, synthetic token IDs arange(L), V=151936, H=2048`
- Warm host wall time per call. One incremental forward on the same inference view, including a fork of a 128-token cache, output projection and device argmax. Excludes prefix creation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 224519680 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Greedy token and all post-step cache tensors match

[Raw paired samples](qwen3_asr_text_head_step_p129.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2648.00 | 2609.59 | 99.90 | 2541.49 | 2869.80 |
| Baseline | 2931.06 | 2904.02 | 98.22 | 2798.18 | 3145.33 |

Candidate wins `40/40` pairs. Median change `-10.14%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
