# qwen4_all40_r8_block_fp8_vector_vs_scalar paired receipt

MetalInfer block_fp8 projections and SwiGLU, direct, vector E4M3 against MetalInfer block_fp8 projections and SwiGLU, direct, scalar E4M3.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=8, E=256, 40 independent layers, top_k=8, K=2048, H=512, E4M3 weights, FP32 scales per 128x128 tile, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All SwiGLU activations and down projections exactly equal BF16 gather_mm in 40 layer(s)

[Raw paired samples](qwen4_all40_r8_block_fp8_vector_vs_scalar.json) · source SHA-256 `802305f0d186948031cc71182172967ef81b8d89db12386dc1ac2474c5d7e040`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 6652.63 | 6646.56 | 40.05 | 6550.33 | 6735.15 |
| Baseline | 6787.77 | 6783.41 | 54.27 | 6697.58 | 6901.02 |

Candidate wins `39/40` pairs. Median change `-2.02%`. Recommendation `inconclusive`.

Independent expert projections on a synthetic BF16 input. Both arms use the same FP8 codes, scales and routes. Only the untimed check expands weights. Both arms include gate, up, SwiGLU and down. Shared routing includes slot construction. Excludes expert selection, shared experts, weighting, combination and all other model work.

The JSON includes the harness and checkpoint digests.
