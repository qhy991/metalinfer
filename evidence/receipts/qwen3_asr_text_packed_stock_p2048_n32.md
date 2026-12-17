# qwen3_asr_text_packed_stock_p2048_n32 paired receipt

MLX-LM inference view with lossless BF16 projections against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes packing 1569067008 extra bytes with peak active MLX memory increase of 1608373812 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_asr_text_packed_stock_p2048_n32.json) · source SHA-256 `8912e85e011245dadb458f2ddc1af70c18521fbbe0d56d14af8604d04665b32a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 229941.83 | 230773.04 | 2464.44 | 223921.58 | 232832.12 |
| Baseline | 273283.03 | 273994.90 | 2644.30 | 266484.25 | 277441.62 |

Candidate wins `40/40` pairs. Median change `-15.77%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
