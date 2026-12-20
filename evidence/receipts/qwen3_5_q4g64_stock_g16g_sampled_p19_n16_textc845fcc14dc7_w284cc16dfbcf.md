# qwen3_5_q4g64_stock_g16g_sampled_p19_n16_textc845fcc14dc7_w284cc16dfbcf paired receipt

stock MLX-LM, MetalInfer auto sampling against same stock MLX-LM, MetalInfer full-sort sampling.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=19, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, raw text, tokenizers 0.23.3, no chat template or added special tokens, V=248320, FP32 sampler input, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 16 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. Includes raw text encoding and final text decoding without special-token filtering. No EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 16 sampled IDs, per-step log probabilities and final cache tensors equal with identical decoded text

[Raw paired samples](qwen3_5_q4g64_stock_g16g_sampled_p19_n16_textc845fcc14dc7_w284cc16dfbcf.json) · source SHA-256 `1524c1e348253a151109948eb27451a0a990affdee5c826f7ef6e8b1cb18e4de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 999381.06 | 999584.38 | 8794.54 | 983046.33 | 1023166.17 |
| Baseline | 1007571.33 | 1007928.50 | 10288.15 | 985715.83 | 1029952.88 |

Candidate wins `29/40` pairs. Median change `-0.83%`. Recommendation `inconclusive`.

Time to first ID starts before encoding. Emission spans the remaining IDs through iterator exhaustion. Final synchronization and text decoding count only toward total time. Values are medians (min to max).

| Arm | First ID (ms) | Subsequent IDs (tokens/s) |
| --- | ---: | ---: |
| Baseline | 238.89 (226.01 to 252.22) | 20.08 (19.63 to 20.51) |
| Candidate | 239.07 (224.95 to 244.75) | 20.30 (19.77 to 20.60) |

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
