# minicpm5_moe_all27_router_r8_bf16_independent_shared paired receipt

MetalInfer bf16 projections and SwiGLU, shared against MLX gather_mm on BF16 and compiled SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=8, E=160, 27 independent layers, top_k=16, K=2048, H=512, BF16 weights, corrected sigmoid router, independent`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All SwiGLU activations and down projections exactly equal BF16 gather_mm in 27 layer(s)

[Raw paired samples](minicpm5_moe_all27_router_r8_bf16_independent_shared.json) · source SHA-256 `a236b3870c9e17c3e1987ca849bf167ce401db037b6be1be5d1ca2855d8ed2f6`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 13030.70 | 12656.06 | 1241.62 | 12318.96 | 18324.92 |
| Baseline | 19460.04 | 19065.83 | 1703.83 | 18322.56 | 27207.69 |

Candidate wins `40/40` pairs. Median change `-33.62%`. Recommendation `candidate`.

Independent expert projections on a synthetic BF16 input. The checkpoint router and its correction select the experts before timing. Both arms include gate, up, SwiGLU and down. Shared routing includes slot construction. Excludes expert selection, shared experts, weighting, combination and all other model work.

The JSON includes the harness and checkpoint digests.
