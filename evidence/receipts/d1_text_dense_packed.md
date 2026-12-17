# d1_text_dense_packed paired receipt

LosslessBF16 gate and up and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `24 independent BF16 rows, one per weight set, K=2048, N=7680`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 24 layers

[Raw paired samples](d1_text_dense_packed.json) · source SHA-256 `8912e85e011245dadb458f2ddc1af70c18521fbbe0d56d14af8604d04665b32a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2053.67 | 2077.76 | 136.17 | 1868.27 | 2279.40 |
| Baseline | 2304.30 | 2286.26 | 52.33 | 2224.48 | 2414.21 |

Candidate wins `39/40` pairs. Median change `-9.12%`. Recommendation `candidate`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices. Excludes 1165965824 bytes of prepared weights. Peak additional active MLX memory was 1233019396 bytes.

The JSON includes the harness and checkpoint digests.
