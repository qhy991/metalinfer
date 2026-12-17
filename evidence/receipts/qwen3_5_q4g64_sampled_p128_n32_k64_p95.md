# qwen3_5_q4g64_sampled_p128_n32_k64_p95 paired receipt

MLX-LM inference view, MetalInfer auto sampling against same MLX-LM inference view, MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L), V=248320, FP32 sampler input, k=64, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_q4g64_sampled_p128_n32_k64_p95.json) · source SHA-256 `ea481a7fd42a91587ad1fe7d93c80312dc0872b2a3ce9974076a3ca8ffe10721`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 218445.79 | 218405.79 | 695.64 | 216907.04 | 220183.08 |
| Baseline | 231211.66 | 231179.31 | 797.33 | 229834.29 | 234013.00 |

Candidate wins `40/40` pairs. Median change `-5.53%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
