# qwen3_asr_text_shared_once_p32_n32 paired receipt

MLX-LM inference view with lossless BF16 projections and shared source matrices prepared on each request against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Includes creating the view and packing 1531648000 extra bytes with peak active MLX memory increase of 1531658240 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_asr_text_shared_once_p32_n32.json) · source SHA-256 `a66af1c415359af2d6e436ccac4a551652e8a85c841bee84fc90326714f917d4`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 168084.95 | 169216.33 | 14137.32 | 152665.42 | 184501.67 |
| Baseline | 199276.49 | 199514.25 | 2609.68 | 194427.50 | 204326.33 |

Candidate wins `40/40` pairs. Median change `-15.19%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
