# qwen3_5_gdn_p2048 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 GDN, from its input projections through its output projection. Includes dispatch, cache wrapper, allocations and mx.eval of output and caches. Excludes embedding, input RMSNorm and preparation of the initial 32-ID cache. 6 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- GDN output, convolution history and FP32 state equal

[Raw paired samples](qwen3_5_gdn_p2048.json) · source SHA-256 `f0a587281958c8b4f17df6f13cd45d68ecb42e92417bde870b8b09563d9d2d1f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 973.14 | 964.54 | 78.13 | 860.73 | 1235.09 |
| Baseline | 1356.93 | 1355.12 | 7.47 | 1340.31 | 1378.72 |

Candidate wins `40/40` pairs. Median change `-28.82%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
