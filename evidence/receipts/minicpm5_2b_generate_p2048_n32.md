# minicpm5_2b_generate_p2048_n32 paired receipt

MLX-LM with MetalInfer operators against stock MLX-LM.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=2048, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache, prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](minicpm5_2b_generate_p2048_n32.json) · source SHA-256 `594bc1d2346b9f85fd2bc323f9a621f113588b440185db4513921d8ff952ef2f`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 312736.38 | 312859.62 | 755.48 | 311070.46 | 314304.96 |
| Baseline | 332587.97 | 332330.62 | 1166.37 | 330233.75 | 335823.29 |

Candidate wins `40/40` pairs. Median change `-5.86%`. Recommendation `candidate`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
