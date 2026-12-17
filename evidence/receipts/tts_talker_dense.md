# tts_talker_dense paired receipt

swiglu_gemv and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `28 independent BF16 rows, one per weight set, K=2048, N=6144`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 28 layers

[Raw paired samples](tts_talker_dense.json) · source SHA-256 `af27e81dace886d78629b96b2a9a73a3b1fc3516aa760f6823091fbea79cab0d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2311.80 | 2360.79 | 112.83 | 2138.96 | 2506.27 |
| Baseline | 2233.20 | 2237.74 | 44.14 | 2153.44 | 2312.29 |

Candidate wins `14/40` pairs. Median change `+5.50%`. Recommendation `inconclusive`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices.

The JSON includes the harness and checkpoint digests.
