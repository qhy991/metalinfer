# qwen3_prefix_extend_p2080_shared2048 paired receipt

extend the prepared prompt prefix against rebuild the longer prefix on the same inference view.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2080, BF16, synthetic token IDs arange(L), shared prefix=2048, suffix=32`
- Warm host wall time per call. One in-memory prefix snapshot with chunk size 2048, including cache materialization. Excludes preparation of the shared parent and subsequent decoding. 3 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All snapshot cache states, byte counts and next-token logits match

[Raw paired samples](qwen3_prefix_extend_p2080_shared2048.json) · source SHA-256 `8168894dfeb9dac55ffcb3dfe113816f1c89153c7145374a81c7c3d2da86eb6a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 9844.52 | 9772.40 | 304.31 | 9670.36 | 11216.62 |
| Baseline | 37665.37 | 37526.08 | 663.34 | 37388.76 | 41359.83 |

Candidate wins `40/40` pairs. Median change `-73.96%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
