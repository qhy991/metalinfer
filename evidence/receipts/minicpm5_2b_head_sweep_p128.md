# minicpm5_2b_head_sweep_p128 paired receipt

5-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=130560, H=2048`
- Warm host wall time per call. One sweep of eight independent single-vector projections with device argmax on precomputed hidden rows. Excludes text-model evaluation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 192968704 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All selected IDs match full BF16 projection at positions [0, 18, 36, 54, 72, 90, 108, 127]

[Raw paired samples](minicpm5_2b_head_sweep_p128.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2113.85 | 2099.22 | 66.28 | 2026.14 | 2295.95 |
| Baseline | 3934.59 | 3904.19 | 175.01 | 3615.14 | 4357.05 |

Candidate wins `40/40` pairs. Median change `-46.23%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
