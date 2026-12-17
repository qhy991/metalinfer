# qwen3_5_gdn_output_p512 paired receipt

gdn_output against MLX-LM RMSNormGated.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=512, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 RMSNorm and SiLU output gate on precomputed recurrence and gate tensors. Includes dispatch, allocation and mx.eval. Excludes the output projection. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All gated head outputs equal MLX-LM

[Raw paired samples](qwen3_5_gdn_output_p512.json) · source SHA-256 `f0a587281958c8b4f17df6f13cd45d68ecb42e92417bde870b8b09563d9d2d1f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 9.84 | 9.77 | 0.37 | 8.95 | 10.93 |
| Baseline | 22.92 | 22.78 | 0.41 | 22.41 | 24.05 |

Candidate wins `40/40` pairs. Median change `-57.10%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
