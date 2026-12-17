# minicpm5_2b_head_step_p129 paired receipt

5-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=129, BF16, synthetic token IDs arange(L), V=130560, H=2048`
- Warm host wall time per call. One incremental forward on the same inference view, including a fork of a 128-token cache, output projection and device argmax. Excludes prefix creation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 192968704 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Greedy token and all post-step cache tensors match

[Raw paired samples](minicpm5_2b_head_step_p129.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 4064.12 | 4025.39 | 111.48 | 3937.93 | 4360.54 |
| Baseline | 4312.51 | 4283.92 | 117.25 | 4158.92 | 4615.98 |

Candidate wins `40/40` pairs. Median change `-6.03%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
