# minicpm5_2b_prefix_extend_p2080_shared2048 paired receipt

extend the prepared prompt prefix against rebuild the longer prefix on the same inference view.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), shared prefix=2048, suffix=32`
- Warm host wall time per call. One in-memory prefix snapshot with chunk size 2048, including cache materialization. Excludes preparation of the shared parent and subsequent decoding. 3 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All snapshot cache states, byte counts and next-token logits match

[Raw paired samples](minicpm5_2b_prefix_extend_p2080_shared2048.json) · source SHA-256 `ac9ecd05e03bbfcda22b31205667f8d2a39ece2d0583fea365654fc1bc03b4b6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 15978.89 | 15973.55 | 70.40 | 15849.97 | 16164.82 |
| Baseline | 102166.31 | 102159.79 | 104.12 | 101960.53 | 102365.29 |

Candidate wins `40/40` pairs. Median change `-84.36%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
