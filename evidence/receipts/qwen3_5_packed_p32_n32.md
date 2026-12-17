# qwen3_5_packed_p32_n32 paired receipt

MLX-LM inference view with lossless BF16 projections against MLX-LM inference view without packing.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes packing 898110976 extra bytes with peak active MLX memory increase of 930713392 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_packed_p32_n32.json) · source SHA-256 `2ed7c6b37bb3c52fc24a7889d24b1bed114dfb6bddccc5f2d6b13121e48d6150`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 83498.08 | 83540.65 | 171.54 | 83130.58 | 83922.08 |
| Baseline | 92816.04 | 92947.65 | 605.73 | 90989.92 | 94156.96 |

Candidate wins `40/40` pairs. Median change `-10.12%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
