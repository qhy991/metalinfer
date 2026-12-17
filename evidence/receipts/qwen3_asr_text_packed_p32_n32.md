# qwen3_asr_text_packed_p32_n32 paired receipt

MLX-LM inference view with lossless BF16 projections against MLX-LM inference view without packing.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes packing 1569067008 extra bytes with peak active MLX memory increase of 1608373812 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_asr_text_packed_p32_n32.json) · source SHA-256 `8912e85e011245dadb458f2ddc1af70c18521fbbe0d56d14af8604d04665b32a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 147498.97 | 147469.23 | 390.59 | 146774.00 | 148769.67 |
| Baseline | 171712.57 | 171674.38 | 955.74 | 169906.71 | 173508.71 |

Candidate wins `40/40` pairs. Median change `-14.10%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
