# tts_talker_dense_packed paired receipt

LosslessBF16 gate and up and MLX down projection against MLX separate projections and MLX-LM SwiGLU.

- Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, MLX `0.32.5`
- Shape `28 independent BF16 rows, one per weight set, K=2048, N=6144`
- Host wall time including dispatch, temporary allocations and mx.eval over 2 queued calls, amortized per call (us). Compilation and warmup excluded.
- 40 pairs, alternating AB and BA order
- Exact BF16 activations and down projections in all 28 layers

[Raw paired samples](tts_talker_dense_packed.json) · source SHA-256 `83978a2edfd04e58fd24cfbe4b015ac39886c2461117768948c0bb4def7060b9`.

| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate | 1997.01 | 2039.33 | 172.04 | 1806.12 | 2290.67 |
| Baseline | 2186.75 | 2181.66 | 34.12 | 2127.21 | 2264.12 |

Candidate wins `36/40` pairs. Median change `-6.52%`. Recommendation `candidate`.

One sweep over independent dense projections on synthetic normal inputs. Includes SwiGLU and each down projection. Excludes all other model work. This is an operator comparison using selected weight matrices. Excludes 1088568576 bytes of prepared weights. Peak additional active MLX memory was 1099825180 bytes.

The JSON includes the harness and checkpoint digests.
