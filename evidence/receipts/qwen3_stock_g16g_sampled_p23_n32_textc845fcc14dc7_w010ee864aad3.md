# qwen3_stock_g16g_sampled_p23_n32_textc845fcc14dc7_w010ee864aad3 paired receipt

stock MLX-LM, MetalInfer auto sampling against same stock MLX-LM, MetalInfer full-sort sampling.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=23, stock embedding weights mlx.core.bfloat16, raw text, tokenizers 0.23.3, no chat template or added special tokens, V=151936, FP32 sampler input, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. Includes raw text encoding and final text decoding without special-token filtering. No EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal with identical decoded text

[Raw paired samples](qwen3_stock_g16g_sampled_p23_n32_textc845fcc14dc7_w010ee864aad3.json) · source SHA-256 `1524c1e348253a151109948eb27451a0a990affdee5c826f7ef6e8b1cb18e4de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 478169.74 | 477726.69 | 6834.66 | 465262.54 | 497955.75 |
| Baseline | 490024.22 | 490306.73 | 5642.38 | 480799.62 | 505161.04 |

Candidate wins `38/40` pairs. Median change `-2.57%`. Recommendation `inconclusive`.

Time to first ID starts before encoding. Emission spans the remaining IDs through iterator exhaustion. Final synchronization and text decoding count only toward total time. Values are medians (min to max).

| Arm | First ID (ms) | Subsequent IDs (tokens/s) |
| --- | ---: | ---: |
| Baseline | 47.88 (38.38 to 56.11) | 71.78 (69.74 to 73.42) |
| Candidate | 47.34 (38.26 to 54.44) | 73.82 (70.60 to 75.01) |

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
