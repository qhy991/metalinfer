# tts_predictor_dense paired receipt

swiglu_gemv and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `5 independent BF16 rows, one per weight set, K=1024, N=3072`
- Host wall time including dispatch, temporary allocations and mx.eval over 6 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 5 layers

[Raw paired samples](tts_predictor_dense.json) · source SHA-256 `af27e81dace886d78629b96b2a9a73a3b1fc3516aa760f6823091fbea79cab0d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 95.17 | 95.02 | 2.60 | 90.20 | 104.84 |
| Baseline | 99.11 | 98.60 | 2.14 | 95.06 | 104.74 |

Candidate wins `37/40` pairs. Median change `-3.63%`. Recommendation `inconclusive`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices.

The JSON includes the harness and checkpoint digests.
