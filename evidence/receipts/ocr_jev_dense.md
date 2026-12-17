# ocr_jev_dense paired receipt

swiglu_gemv and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `24 independent BF16 rows, one per weight set, K=2048, N=6144`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 24 layers

[Raw paired samples](ocr_jev_dense.json) · source SHA-256 `af27e81dace886d78629b96b2a9a73a3b1fc3516aa760f6823091fbea79cab0d`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1977.50 | 1981.78 | 105.92 | 1783.21 | 2162.60 |
| Baseline | 1937.73 | 1923.03 | 68.18 | 1839.79 | 2220.65 |

Candidate wins `16/40` pairs. Median change `+3.06%`. Recommendation `inconclusive`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices.

The JSON includes the harness and checkpoint digests.
