# minicpm5_2b_nucleus_request_p128_n32 paired receipt

MLX-LM inference view, MetalInfer radix sampling against same MLX-LM inference view, MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=130560, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm5_2b_nucleus_request_p128_n32.json) · source SHA-256 `1119faa598b8b95397b1a5ec5ad981392b2dcc2b5957e2d9fdfe1e42b5a70cdf`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 232698.78 | 232682.23 | 856.17 | 230986.38 | 234494.71 |
| Baseline | 235837.08 | 235550.04 | 1122.86 | 234233.42 | 238939.29 |

Candidate wins `40/40` pairs. Median change `-1.22%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
