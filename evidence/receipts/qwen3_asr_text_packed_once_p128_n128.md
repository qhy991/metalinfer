# qwen3_asr_text_packed_once_p128_n128 paired receipt

MLX-LM inference view with lossless BF16 projections prepared on each request against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 128 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Includes creating the view and packing 1569067008 extra bytes with peak active MLX memory increase of 1599815712 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 128 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_asr_text_packed_once_p128_n128.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 591976.65 | 590620.27 | 15892.34 | 573601.25 | 611303.25 |
| Baseline | 757429.41 | 754159.00 | 17007.76 | 745131.33 | 856736.00 |

Candidate wins `40/40` pairs. Median change `-21.68%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
