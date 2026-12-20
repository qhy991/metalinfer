# qwen3_stock_g16g_prefix_p513_n32_shared512_w67fe922338ff paired receipt

stock MLX-LM, forked MetalInfer prefix against same stock MLX-LM, fresh prompt cache.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=513, stock embedding weights mlx.core.bfloat16, synthetic token IDs arange(L), shared prefix=512, suffix=1, greedy`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fork and suffix processing versus fresh prefill of all IDs, excluding preparation of the 512-ID prefix (58720256 cache bytes), 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_stock_g16g_prefix_p513_n32_shared512_w67fe922338ff.json) · source SHA-256 `1524c1e348253a151109948eb27451a0a990affdee5c826f7ef6e8b1cb18e4de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 471004.57 | 470876.10 | 5450.30 | 461120.79 | 481913.08 |
| Baseline | 624413.66 | 624695.33 | 8282.61 | 600265.96 | 643645.75 |

Candidate wins `40/40` pairs. Median change `-24.62%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
