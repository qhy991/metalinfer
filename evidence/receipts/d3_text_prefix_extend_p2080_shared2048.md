# d3_text_prefix_extend_p2080_shared2048 paired receipt

extend the prepared prompt prefix against rebuild the longer prefix on the same inference view.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), shared prefix=2048, suffix=32`
- Warm host wall time per call. One in-memory prefix snapshot with chunk size 2048, including cache materialization. Excludes preparation of the shared parent and subsequent decoding. 3 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All snapshot cache states, byte counts and next-token logits match

[Raw paired samples](d3_text_prefix_extend_p2080_shared2048.json) · source SHA-256 `5e5729ce0bd8567395086d7b49b5890f6c442e99733ff3bae4b407de9f50ca2e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 4114.92 | 4114.84 | 90.39 | 3965.75 | 4549.60 |
| Baseline | 42302.16 | 42217.25 | 353.81 | 42043.54 | 44118.04 |

Candidate wins `40/40` pairs. Median change `-90.25%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
