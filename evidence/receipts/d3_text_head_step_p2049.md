# d3_text_head_step_p2049 paired receipt

4-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2049, BF16, synthetic token IDs arange(L), V=248320, H=1024`
- Warm host wall time per call. One incremental forward on the same inference view, including a fork of a 2048-token cache, output projection and device argmax. Excludes prefix creation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 152233984 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Greedy token and all post-step cache tensors match

[Raw paired samples](d3_text_head_step_p2049.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1798.32 | 1803.19 | 62.67 | 1685.92 | 1941.07 |
| Baseline | 1995.53 | 1993.77 | 64.25 | 1884.74 | 2127.32 |

Candidate wins `40/40` pairs. Median change `-9.56%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
