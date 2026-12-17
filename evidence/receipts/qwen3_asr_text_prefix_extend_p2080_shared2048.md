# qwen3_asr_text_prefix_extend_p2080_shared2048 paired receipt

extend the prepared prompt prefix against rebuild the longer prefix on the same inference view.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), shared prefix=2048, suffix=32`
- Warm host wall time per call. One in-memory prefix snapshot with chunk size 2048, including cache materialization. Excludes preparation of the shared parent and subsequent decoding. 3 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All snapshot cache states, byte counts and next-token logits match

[Raw paired samples](qwen3_asr_text_prefix_extend_p2080_shared2048.json) · source SHA-256 `ac9ecd05e03bbfcda22b31205667f8d2a39ece2d0583fea365654fc1bc03b4b6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 11522.34 | 11511.00 | 102.12 | 11413.92 | 12107.35 |
| Baseline | 71862.40 | 71783.17 | 461.96 | 71565.26 | 74622.40 |

Candidate wins `40/40` pairs. Median change `-83.96%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
