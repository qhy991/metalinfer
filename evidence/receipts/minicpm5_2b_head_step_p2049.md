# minicpm5_2b_head_step_p2049 paired receipt

5-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2049, BF16, synthetic token IDs arange(L), V=130560, H=2048`
- Warm host wall time per call. One incremental forward on the same inference view, including a fork of a 2048-token cache, output projection and device argmax. Excludes prefix creation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 192968704 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Greedy token and all post-step cache tensors match

[Raw paired samples](minicpm5_2b_head_step_p2049.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 4253.00 | 4246.47 | 100.37 | 4077.84 | 4448.56 |
| Baseline | 4501.92 | 4501.07 | 83.61 | 4333.08 | 4731.22 |

Candidate wins `40/40` pairs. Median change `-5.66%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
