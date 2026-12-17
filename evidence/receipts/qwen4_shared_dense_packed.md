# qwen4_shared_dense_packed paired receipt

LosslessBF16 gate and up and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `40 independent BF16 rows, one per weight set, K=2048, N=512`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 40 layers

[Raw paired samples](qwen4_shared_dense_packed.json) · source SHA-256 `50f04348b54605b4eaedf90e278eaeaa9c3acc976522769b215294d1bdcb4d9c`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 477.73 | 476.17 | 12.93 | 448.79 | 528.85 |
| Baseline | 591.86 | 588.77 | 21.97 | 564.23 | 680.56 |

Candidate wins `40/40` pairs. Median change `-19.13%`. Recommendation `candidate`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices. Excludes 130302720 bytes of prepared weights. Peak additional active MLX memory was 136134816 bytes.

The JSON includes the harness and checkpoint digests.
