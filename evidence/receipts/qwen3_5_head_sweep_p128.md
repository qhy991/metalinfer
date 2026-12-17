# qwen3_5_head_sweep_p128 paired receipt

4-bit screening and exact BF16 winner against full BF16 projection and MLX argmax.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, H=1024`
- Warm host wall time per call. One sweep of eight independent single-vector projections with device argmax on precomputed hidden rows. Excludes text-model evaluation and token readback. Includes dispatch, temporary allocations and mx.eval. Excludes one-time preparation of 152233984 extra bytes. 4 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All selected IDs match full BF16 projection at positions [0, 18, 36, 54, 72, 90, 108, 127]

[Raw paired samples](qwen3_5_head_sweep_p128.json) · source SHA-256 `0b952f69ef6395838325750cdfc839857aa26412038f2c4979452b459c0af176`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1957.49 | 1942.71 | 78.63 | 1836.18 | 2158.70 |
| Baseline | 3316.91 | 3282.00 | 305.58 | 2761.82 | 4054.45 |

Candidate wins `40/40` pairs. Median change `-40.81%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
