# d3_text_gates_request_p32_n32_w71769a7e7f4b paired receipt

MetalInfer view with inline GDN gate projections against same MetalInfer view with separate MLX GDN gate projections.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=32, BF16, synthetic token IDs arange(L)`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 greedy IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 greedy IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](d3_text_gates_request_p32_n32_w71769a7e7f4b.json) · source SHA-256 `8646d06e33119cde91cd9db29638ec30afeafa5ade50ca205522b5a8b8d695c5`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 93072.66 | 92976.31 | 586.59 | 92201.54 | 94259.33 |
| Baseline | 92514.39 | 92351.46 | 634.61 | 91256.88 | 93758.00 |

Candidate wins `13/40` pairs. Median change `+0.68%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs D3-Lite text backbone without the readout or vision modules.

The JSON includes the harness and checkpoint digests.
