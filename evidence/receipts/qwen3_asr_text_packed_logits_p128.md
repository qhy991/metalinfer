# qwen3_asr_text_packed_logits_p128 paired receipt

LosslessBF16 against MLX BF16 matvec.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=151936, H=2048`
- Warm host wall time per call. Full BF16 logits from one precomputed hidden row, including dispatch and mx.eval. Excludes packing 480353280 extra bytes with peak active MLX memory increase of 519393940 bytes. 32 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All BF16 logits match the raw projection at prompt positions [0, 64, 127]

[Raw paired samples](qwen3_asr_text_packed_logits_p128.json) · source SHA-256 `8912e85e011245dadb458f2ddc1af70c18521fbbe0d56d14af8604d04665b32a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 503.48 | 501.77 | 11.20 | 488.40 | 529.30 |
| Baseline | 598.79 | 600.02 | 13.84 | 573.55 | 630.25 |

Candidate wins `40/40` pairs. Median change `-16.37%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
