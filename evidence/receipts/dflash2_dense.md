# dflash2_dense paired receipt

swiglu_gemv and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `5 independent BF16 rows, one per weight set, K=2048, N=6144`
- Host wall time including dispatch, temporary allocations and mx.eval over 6 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 5 layers

[Raw paired samples](dflash2_dense.json) · source SHA-256 `552efb7b4f6a51976d4a6625f0759bf5a4c1454b250149deade541d3402abdac`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 393.09 | 389.21 | 41.70 | 343.93 | 482.69 |
| Baseline | 419.12 | 407.92 | 27.40 | 378.54 | 490.99 |

Candidate wins `27/40` pairs. Median change `-4.59%`. Recommendation `inconclusive`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices.

The JSON includes the harness and checkpoint digests.
