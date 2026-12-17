# lfm3_dense_packed paired receipt

LosslessBF16 gate and up and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `24 independent BF16 rows, one per weight set, K=2048, N=7680`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 24 layers

[Raw paired samples](lfm3_dense_packed.json) · source SHA-256 `552efb7b4f6a51976d4a6625f0759bf5a4c1454b250149deade541d3402abdac`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 2075.98 | 2079.85 | 167.76 | 1861.50 | 2560.42 |
| Baseline | 2340.57 | 2306.82 | 91.84 | 2220.35 | 2676.12 |

Candidate wins `38/40` pairs. Median change `-9.84%`. Recommendation `candidate`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices. Excludes 1166092544 bytes of prepared weights. Peak additional active MLX memory was 1180074012 bytes.

The JSON includes the harness and checkpoint digests.
