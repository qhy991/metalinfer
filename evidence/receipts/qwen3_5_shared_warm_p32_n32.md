# qwen3_5_shared_warm_p32_n32 paired receipt

MLX-LM inference view with lossless BF16 projections and shared source matrices against same inference view with independent raw groups.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes packing 876695552 extra bytes with peak active MLX memory increase of 876904448 bytes. Excludes preparing 898110976 extra bytes for the control with peak active MLX memory increase of 914702340 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_shared_warm_p32_n32.json) · source SHA-256 `a66af1c415359af2d6e436ccac4a551652e8a85c841bee84fc90326714f917d4`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 85748.16 | 85322.04 | 1651.52 | 84751.96 | 94863.25 |
| Baseline | 85864.05 | 85527.92 | 995.00 | 84941.46 | 89552.29 |

Candidate wins `28/40` pairs. Median change `-0.24%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
