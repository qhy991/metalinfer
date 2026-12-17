# d3_text_shared_warm_p32_n32 paired receipt

MLX-LM inference view with lossless BF16 projections and shared source matrices against same inference view with independent raw groups.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes packing 876695552 extra bytes with peak active MLX memory increase of 876904448 bytes. Excludes preparing 897971456 extra bytes for the control with peak active MLX memory increase of 914505732 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](d3_text_shared_warm_p32_n32.json) · source SHA-256 `a66af1c415359af2d6e436ccac4a551652e8a85c841bee84fc90326714f917d4`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 85547.46 | 85460.46 | 419.67 | 85121.96 | 87505.42 |
| Baseline | 85746.53 | 85364.02 | 1058.89 | 84816.50 | 89475.75 |

Candidate wins `16/40` pairs. Median change `+0.11%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
