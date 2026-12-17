# d3_text_nucleus_optimized_p128_n32 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=248320, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. Excludes preparing 897971456 extra packed bytes with peak active MLX memory increase of 914505732 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](d3_text_nucleus_optimized_p128_n32.json) · source SHA-256 `ab5915fe3ba65db8739991f5403263cca7c91c60f6615ca03884cb182e1a321a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 105896.28 | 105197.15 | 1743.46 | 103771.62 | 110675.29 |
| Baseline | 249193.32 | 248566.79 | 1959.45 | 246899.75 | 256444.29 |

Candidate wins `40/40` pairs. Median change `-57.68%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
