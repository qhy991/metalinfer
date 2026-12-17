# qwen3_head_step_p2049 paired receipt

4-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2049, BF16, synthetic token IDs arange(L), V=151936, H=1024`
- Warm host wall time per call. One incremental forward on the same inference view, including a fork of a 2048-token cache, output projection and device argmax. Excludes prefix creation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 93246976 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Greedy token and all post-step cache tensors match

[Raw paired samples](qwen3_head_step_p2049.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2457.77 | 2457.38 | 84.28 | 2327.20 | 2704.86 |
| Baseline | 2590.33 | 2594.03 | 80.31 | 2429.40 | 2798.73 |

Candidate wins `34/40` pairs. Median change `-5.27%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
