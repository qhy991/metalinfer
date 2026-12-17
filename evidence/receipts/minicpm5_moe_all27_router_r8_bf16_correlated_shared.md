# minicpm5_moe_all27_router_r8_bf16_correlated_shared paired receipt

MetalInfer bf16 projections and SwiGLU, shared against MLX gather_mm on BF16 and compiled SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `R=8, E=160, 27 independent layers, top_k=16, K=2048, H=512, BF16 weights, corrected sigmoid router, correlated`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- All SwiGLU activations and down projections exactly equal BF16 gather_mm in 27 layer(s)

[Raw paired samples](minicpm5_moe_all27_router_r8_bf16_correlated_shared.json) · source SHA-256 `0ca7e5e9f93b98380ed5c97854726ed49b53bfe2dd2a4c80bfc5605f41dd8d5e`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 3788.50 | 3766.56 | 106.50 | 3589.27 | 4010.65 |
| Baseline | 10953.05 | 10963.66 | 239.72 | 10446.52 | 11788.31 |

Candidate wins `40/40` pairs. Median change `-65.65%`. Recommendation `candidate`.

Independent expert projections on a synthetic BF16 input. The checkpoint router and its correction select the experts before timing. Both arms include gate, up, SwiGLU and down. Shared routing includes slot construction. Excludes expert selection, shared experts, weighting, combination and all other model work.

The JSON includes the harness and checkpoint digests.
