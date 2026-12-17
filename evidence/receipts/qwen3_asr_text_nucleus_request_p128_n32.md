# qwen3_asr_text_nucleus_request_p128_n32 paired receipt

MLX-LM inference view, MetalInfer radix sampling against same MLX-LM inference view, MetalInfer full-sort sampling.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `B=1, L=128, BF16, synthetic token IDs arange(L), V=151936, BF16 log probabilities, uncapped p=0.95, T=1, seed 42`
- Warm host wall time per call. One complete MLX-LM generate_step iterator, fresh cache and prompt processing, 32 sampled IDs, MLX-LM lookahead, stream synchronization and ID check. No tokenization, detokenization or EOS stop. 1 call(s) per sample. Loading, compilation and 6 warmups excluded.
- 40 pairs, alternating AB and BA order
- All 32 sampled IDs, per-step log probabilities and final cache tensors equal

[Raw paired samples](qwen3_asr_text_nucleus_request_p128_n32.json) · source SHA-256 `ea481a7fd42a91587ad1fe7d93c80312dc0872b2a3ce9974076a3ca8ffe10721`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 185482.30 | 185228.52 | 1035.98 | 184031.62 | 188532.04 |
| Baseline | 190924.86 | 190948.60 | 904.07 | 189131.00 | 193150.38 |

Candidate wins `40/40` pairs. Median change `-3.00%`. Recommendation `inconclusive`.

MLX-LM `0.32.2` runs Qwen3-ASR text backbone without audio encoding.

The JSON includes the harness and checkpoint digests.
