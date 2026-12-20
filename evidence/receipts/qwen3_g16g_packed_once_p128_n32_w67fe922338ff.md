# qwen3_g16g_packed_once_p128_n32_w67fe922338ff paired receipt

MLX-LM inference view with lossless BF16 projections prepared on each request against stock MLX-LM.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=128, stock embedding weights mlx.core.bfloat16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Includes creating the view and packing 512500992 extra bytes with peak active MLX memory increase of 533479540 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_g16g_packed_once_p128_n32_w67fe922338ff.json) · source SHA-256 `a0cd2580356311634eece83ac335ad05ed3652c3aa76fb8a0dd94f094b72b173`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 449894.55 | 449459.33 | 7496.88 | 431632.71 | 469620.79 |
| Baseline | 491854.21 | 491355.04 | 7475.06 | 476474.75 | 512361.67 |

Candidate wins `40/40` pairs. Median change `-8.53%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
