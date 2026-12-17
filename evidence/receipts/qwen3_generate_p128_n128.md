# qwen3_generate_p128_n128 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 128 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 128 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_generate_p128_n128.json) · source SHA-256 `581514646647f2ff28eec52603a8a7d3dc530fb16d092f9fb025c93f963503c2`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 328449.49 | 328441.67 | 341.05 | 327951.83 | 329358.29 |
| Baseline | 336429.70 | 336373.10 | 349.59 | 335855.92 | 337459.50 |

Candidate wins `40/40` pairs. Median change `-2.36%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
