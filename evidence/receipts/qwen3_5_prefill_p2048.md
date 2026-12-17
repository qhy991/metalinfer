# qwen3_5_prefill_p2048 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One fresh prompt cache, model dispatch and mx.eval of all cache states. Excludes the unused final logits and cache clearing. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All prompt logits and all cache tensors equal

[Raw paired samples](qwen3_5_prefill_p2048.json) · source SHA-256 `f0a587281958c8b4f17df6f13cd45d68ecb42e92417bde870b8b09563d9d2d1f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 37974.39 | 37962.31 | 117.28 | 37812.67 | 38410.75 |
| Baseline | 40927.75 | 40889.52 | 113.01 | 40741.62 | 41261.25 |

Candidate wins `40/40` pairs. Median change `-7.16%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
