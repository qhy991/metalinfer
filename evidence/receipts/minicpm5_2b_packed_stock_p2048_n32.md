# minicpm5_2b_packed_stock_p2048_n32 paired receipt

MLX-LM inference view with lossless BF16 projections against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes packing 2045292544 extra bytes with peak active MLX memory increase of 2079167376 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm5_2b_packed_stock_p2048_n32.json) · source SHA-256 `2ed7c6b37bb3c52fc24a7889d24b1bed114dfb6bddccc5f2d6b13121e48d6150`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 291763.63 | 291753.04 | 632.58 | 290789.71 | 293535.08 |
| Baseline | 332698.89 | 332460.10 | 1509.25 | 330750.21 | 339463.67 |

Candidate wins `40/40` pairs. Median change `-12.24%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
