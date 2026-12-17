# qwen3_5_q4g64_nucleus_optimized_p128_n32 paired receipt

MLX-LM inference view with MetalInfer auto sampling against stock MLX-LM with MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L), V=248320, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_q4g64_nucleus_optimized_p128_n32.json) · source SHA-256 `2d9a23cd81e8de7dd8a73168d420dab122f81d7df06e6e9938ea11020e10f34d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 232835.30 | 232935.69 | 558.13 | 231324.29 | 234036.92 |
| Baseline | 276847.79 | 276810.19 | 357.83 | 276134.67 | 277547.38 |

Candidate wins `40/40` pairs. Median change `-15.85%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
