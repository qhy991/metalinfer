# qwen3_5_head_step_p2049 paired receipt

4-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2049, BF16, synthetic token IDs arange(L), V=248320, H=1024`
- Warm host wall time per call. One incremental forward on the same inference view, including a fork of a 2048-token cache, output projection and device argmax. Excludes prefix creation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 152233984 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Greedy token and all post-step cache tensors match

[Raw paired samples](qwen3_5_head_step_p2049.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1855.84 | 1838.81 | 70.56 | 1745.08 | 2100.40 |
| Baseline | 2056.44 | 2064.72 | 66.81 | 1940.35 | 2156.09 |

Candidate wins `40/40` pairs. Median change `-10.94%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
