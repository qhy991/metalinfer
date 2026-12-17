# qwen3_5_q4g64_gates_request_p32_n32_we3d50960af12 paired receipt

MetalInfer view with inline GDN gate projections against same MetalInfer view with separate MLX GDN gate projections.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, 4-bit affine GDN projections, group size 64, 16 key and 32 value heads, BF16 activations, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_5_q4g64_gates_request_p32_n32_we3d50960af12.json) · source SHA-256 `8646d06e33119cde91cd9db29638ec30afeafa5ade50ca205522b5a8b8d695c5`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 205762.52 | 205544.40 | 927.81 | 203824.62 | 209163.62 |
| Baseline | 204414.19 | 204423.83 | 528.80 | 203101.92 | 205549.04 |

Candidate wins `3/40` pairs. Median change `+0.55%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs text inference with the original affine Q4 weights in both arms.

The JSON includes the harness and checkpoint digests.
