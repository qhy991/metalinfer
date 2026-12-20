# qwen3_5_q4g64_stock_g16g_sampled_p19_n32_textc845fcc14dc7_w284cc16dfbcf paired receipt

stock MLX-LM, MetalInfer auto sampling against same stock MLX-LM, MetalInfer full-sort sampling.

- Apple M4 (`applegpu_g16g`), Darwin 27.0.1, MLX `0.32.5`
- Shape `B=1, L=19, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, raw text, tokenizers 0.23.3, no chat template or added special tokens, V=248320, FP32 sampler input, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. Includes raw text encoding and final text decoding without special-token filtering. No EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal with identical decoded text

[Raw paired samples](qwen3_5_q4g64_stock_g16g_sampled_p19_n32_textc845fcc14dc7_w284cc16dfbcf.json) · source SHA-256 `1524c1e348253a151109948eb27451a0a990affdee5c826f7ef6e8b1cb18e4de`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1776277.64 | 1777631.08 | 9775.12 | 1759002.58 | 1797383.00 |
| Baseline | 1794604.50 | 1793995.75 | 15832.18 | 1764060.71 | 1862452.58 |

Candidate wins `36/40` pairs. Median change `-0.91%`. Recommendation `inconclusive`.

Time to first ID starts before encoding. Emission spans the remaining IDs through iterator exhaustion. Final synchronization and text decoding count only toward total time. Values are medians (min to max).

| Arm | First ID (ms) | Subsequent IDs (tokens/s) |
| --- | ---: | ---: |
| Baseline | 240.46 (228.11 to 249.09) | 20.25 (19.49 to 20.48) |
| Candidate | 239.26 (222.64 to 251.99) | 20.46 (20.19 to 20.64) |

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
