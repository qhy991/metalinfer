# minicpm5_2b_packed_once_p128_n128 paired receipt

MLX-LM inference view with lossless BF16 projections prepared on each request against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 128 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Includes creating the view and packing 2045292544 extra bytes with peak active MLX memory increase of 2062352388 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 128 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm5_2b_packed_once_p128_n128.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 783848.83 | 780657.88 | 17889.02 | 759910.33 | 806355.54 |
| Baseline | 948544.17 | 947372.81 | 5431.57 | 938763.79 | 969218.58 |

Candidate wins `40/40` pairs. Median change `-17.60%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
