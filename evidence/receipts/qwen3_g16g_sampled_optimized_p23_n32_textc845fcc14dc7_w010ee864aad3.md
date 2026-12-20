# qwen3_g16g_sampled_optimized_p23_n32_textc845fcc14dc7_w010ee864aad3 paired receipt

MLX-LM inference view with MetalInfer auto sampling and lossless BF16 projections against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=23, stock embedding weights mlx.core.bfloat16, raw text, tokenizers 0.23.3, no chat template or added special tokens, V=151936, FP32 sampler input, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. Includes raw text encoding and final text decoding without special-token filtering. No EOS stop. Excludes preparing 512500992 extra packed bytes with peak active MLX memory increase of 533479540 bytes. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal with identical decoded text

[Raw paired samples](qwen3_g16g_sampled_optimized_p23_n32_textc845fcc14dc7_w010ee864aad3.json) · source SHA-256 `a0cd2580356311634eece83ac335ad05ed3652c3aa76fb8a0dd94f094b72b173`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 405740.00 | 405101.60 | 6334.67 | 394030.17 | 423577.42 |
| Baseline | 476288.96 | 476840.48 | 4914.98 | 465389.62 | 487263.88 |

Candidate wins `40/40` pairs. Median change `-15.04%`. Recommendation `candidate`.

Time to first ID starts before encoding. Emission spans the remaining IDs through iterator exhaustion. Final synchronization and text decoding count only toward total time. Values are medians (min to max).

| Arm | First ID (ms) | Subsequent IDs (tokens/s) |
| --- | ---: | ---: |
| Baseline | 47.50 (38.16 to 50.18) | 73.94 (72.50 to 74.57) |
| Candidate | 45.09 (36.47 to 59.60) | 88.57 (84.49 to 89.94) |

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
