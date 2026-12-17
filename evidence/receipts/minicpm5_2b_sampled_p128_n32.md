# minicpm5_2b_sampled_p128_n32 paired receipt

MLX-LM inference view, MetalInfer auto sampling against same MLX-LM inference view, MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=130560, FP32 log probabilities, k=20, p=0.95, T=0.6, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache, prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm5_2b_sampled_p128_n32.json) · source SHA-256 `1b9c88b85fcaa0cc07e8c5784f469ca9e1149ea5116ad3f2c4f4dcc86f5e027b`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 228132.37 | 228128.56 | 762.67 | 226477.21 | 229816.33 |
| Baseline | 234723.43 | 234722.44 | 744.26 | 233446.00 | 236603.92 |

Candidate wins `40/40` pairs. Median change `-2.81%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
