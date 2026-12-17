# qwen3_asr_text_mlp_p1 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=1, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. Layer 0 gate, up and down projections plus SwiGLU. Includes dispatch, allocations and mx.eval. Excludes embedding and input normalization. 128 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- Dense feed-forward output equal

[Raw paired samples](qwen3_asr_text_mlp_p1.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 78.10 | 79.01 | 5.70 | 69.38 | 88.94 |
| Baseline | 62.54 | 65.03 | 4.41 | 53.57 | 68.82 |

Candidate wins `0/40` pairs. Median change `+21.50%`. Recommendation `baseline`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
