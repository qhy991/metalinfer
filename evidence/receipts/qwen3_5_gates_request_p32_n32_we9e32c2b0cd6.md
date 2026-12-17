# qwen3_5_gates_request_p32_n32_we9e32c2b0cd6 paired receipt

MetalInfer view with inline GDN gate projections against same MetalInfer view with separate MLX GDN gate projections.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_gates_request_p32_n32_we9e32c2b0cd6.json) · source SHA-256 `8646d06e33119cde91cd9db29638ec30afeafa5ade50ca205522b5a8b8d695c5`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 93061.65 | 92959.02 | 735.49 | 91598.88 | 95326.54 |
| Baseline | 92425.19 | 92484.79 | 521.86 | 91499.96 | 93477.25 |

Candidate wins `9/40` pairs. Median change `+0.51%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference.

The JSON includes the harness and checkpoint digests.
