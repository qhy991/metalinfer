# ocr_jev_dense_packed paired receipt

LosslessBF16 gate and up and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `24 independent BF16 rows, one per weight set, K=2048, N=6144`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 24 layers

[Raw paired samples](ocr_jev_dense_packed.json) · source SHA-256 `8912e85e011245dadb458f2ddc1af70c18521fbbe0d56d14af8604d04665b32a`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1708.46 | 1769.82 | 129.02 | 1550.31 | 1912.88 |
| Baseline | 1891.21 | 1883.28 | 48.51 | 1820.25 | 2049.12 |

Candidate wins `39/40` pairs. Median change `-6.02%`. Recommendation `candidate`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices. Excludes 932979200 bytes of prepared weights. Peak additional active MLX memory was 986636804 bytes.

The JSON includes the harness and checkpoint digests.
