# d3_text_packed_once_p128_n128 paired receipt

MLX-LM inference view with lossless BF16 projections prepared on each request against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 128 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Includes creating the view and packing 897971456 extra bytes with peak active MLX memory increase of 914505732 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 128 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](d3_text_packed_once_p128_n128.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 336066.23 | 335608.50 | 10086.14 | 325254.92 | 348221.00 |
| Baseline | 405213.92 | 405711.81 | 1885.05 | 401782.42 | 408144.79 |

Candidate wins `40/40` pairs. Median change `-17.28%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
