# d3_text_head_p128 paired receipt

4-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, H=1024`
- Warm host wall time per call. Output projection and device argmax on the last precomputed hidden row. Excludes text-model evaluation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 152233984 extra bytes. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Selected IDs match full BF16 projection at prompt positions [0, 64, 127]

[Raw paired samples](d3_text_head_p128.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 237.48 | 237.57 | 3.08 | 230.04 | 244.00 |
| Baseline | 484.30 | 480.39 | 10.18 | 473.79 | 509.54 |

Candidate wins `40/40` pairs. Median change `-50.55%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
