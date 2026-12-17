# tts_predictor_dense_packed paired receipt

LosslessBF16 gate and up and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `5 independent BF16 rows, one per weight set, K=1024, N=3072`
- Host wall time including dispatch, temporary allocations and mx.eval over 6 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 5 layers

[Raw paired samples](tts_predictor_dense_packed.json) · source SHA-256 `8912e85e011245dadb458f2ddc1af70c18521fbbe0d56d14af8604d04665b32a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 244.72 | 257.56 | 36.24 | 171.88 | 291.75 |
| Baseline | 265.71 | 282.29 | 41.16 | 161.56 | 334.15 |

Candidate wins `30/40` pairs. Median change `-8.76%`. Recommendation `candidate`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices. Excludes 48602368 bytes of prepared weights. Peak additional active MLX memory was 62014960 bytes.

The JSON includes the harness and checkpoint digests.
