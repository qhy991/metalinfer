# qwen3_stock_g16g_sampled_p128_n32_w67fe922338ff paired receipt

stock MLX-LM, MetalInfer auto sampling against same stock MLX-LM, MetalInfer full-sort sampling.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=128, stock embedding weights mlx.core.bfloat16, synthetic token IDs arange(L), V=151936, FP32 sampler input, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_stock_g16g_sampled_p128_n32_w67fe922338ff.json) · source SHA-256 `1524c1e348253a151109948eb27451a0a990affdee5c826f7ef6e8b1cb18e4de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 509844.47 | 508247.27 | 10071.47 | 493420.58 | 542176.21 |
| Baseline | 520077.02 | 519719.12 | 6156.62 | 505289.62 | 532758.92 |

Candidate wins `37/40` pairs. Median change `-2.21%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
