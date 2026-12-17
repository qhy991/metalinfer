# Block selection against full sorting

[Raw paired samples](topk-g17d.json) from Apple M5 Ultra (`applegpu_g17d`),
macOS 27.2.1, MLX 0.32.5. Each row is a separate run of 40 alternating
AB/BA pairs under both Metal locks. Source SHA-256 `9003a8d9224e10f51a00453245b04a19bbb654f3f3ce62593adb01068541e4c7`.

Both arms call `sample_topkp_gpu` on normally distributed FP32 logits
(MLX seed 14) with temperature 0.7, sampling seed 42 and position 100.
The ordered prefix matched full stable sorting and the token IDs matched
the host sampler. These are synthetic inputs, including the last three
rows with vocabulary sizes taken from local checkpoint configurations.

Times include dispatch, temporary allocations and one `mx.eval` for eight
queued calls, divided by eight. Input generation, compilation, correctness
checks, warmup at the same queue depth and host token readback are excluded.
Each cell gives the median and observed range in microseconds.

| Rows | Vocabulary | k | Top-p | Blocked µs | Full µs | Change | Blocked wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 16384 | 40 | 0.95 | 39.39 (35.74–44.02) | 88.12 (85.73–91.97) | -55.30% | 40/40 |
| 1 | 131072 | 40 | 0.95 | 108.96 (106.98–112.16) | 314.29 (311.55–333.88) | -65.33% | 40/40 |
| 4 | 131072 | 40 | 0.95 | 106.73 (103.84–112.61) | 326.80 (323.13–335.48) | -67.34% | 40/40 |
| 4 | 16384 | 40 | 1.0 | 35.78 (30.03–45.37) | 85.98 (80.42–96.15) | -58.39% | 40/40 |
| 1 | 131072 | 40 | 1.0 | 58.66 (55.78–63.76) | 137.39 (130.44–144.15) | -57.30% | 40/40 |
| 4 | 131072 | 40 | 1.0 | 63.00 (60.70–66.91) | 171.53 (164.86–178.08) | -63.27% | 40/40 |
| 1 | 151936 | 20 | 0.95 | 96.41 (93.60–99.56) | 359.25 (353.65–376.96) | -73.16% | 40/40 |
| 1 | 201024 | 20 | 0.95 | 116.38 (112.78–133.04) | 445.83 (438.69–454.21) | -73.90% | 40/40 |
| 1 | 248320 | 20 | 0.95 | 155.50 (148.88–166.37) | 518.82 (509.75–529.56) | -70.03% | 40/40 |

Reproduce a row using `uv run metalinfer tune --op topk --case ROWS VOCAB K P --lock /tmp/enginetailor-metal.lock`.
The profile records timestamps and all raw samples. The selection policy
requires a median time reduction of at least 5% and at least 30 wins in 40 pairs.
