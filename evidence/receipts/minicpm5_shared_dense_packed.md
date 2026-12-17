# minicpm5_shared_dense_packed paired receipt

LosslessBF16 gate and up and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `27 independent BF16 rows, one per weight set, K=2048, N=512`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 27 layers

[Raw paired samples](minicpm5_shared_dense_packed.json) · source SHA-256 `552efb7b4f6a51976d4a6625f0759bf5a4c1454b250149deade541d3402abdac`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 339.60 | 336.34 | 12.11 | 318.48 | 380.10 |
| Baseline | 430.89 | 429.42 | 15.39 | 403.35 | 471.42 |

Candidate wins `40/40` pairs. Median change `-21.67%`. Recommendation `candidate`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices. Excludes 87716608 bytes of prepared weights. Peak additional active MLX memory was 91668588 bytes.

The JSON includes the harness and checkpoint digests.
