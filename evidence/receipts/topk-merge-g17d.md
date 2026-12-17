# Fused sampling against block selection with sorting

[Raw paired samples](topk-merge-g17d.json) from Apple M5 Ultra (`applegpu_g17d`),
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

| Rows | Vocabulary | k | Top-p | Fused µs | Blocked µs | Change | Fused wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 16384 | 40 | 0.95 | 32.53 (30.52–37.93) | 39.24 (37.68–42.64) | -17.10% | 40/40 |
| 1 | 131072 | 40 | 0.95 | 52.22 (47.49–55.82) | 108.29 (106.35–110.62) | -51.78% | 40/40 |
| 4 | 131072 | 40 | 0.95 | 49.90 (47.86–53.77) | 104.60 (102.78–108.56) | -52.30% | 40/40 |
| 4 | 16384 | 40 | 1.0 | 27.95 (25.18–30.20) | 32.77 (31.49–38.46) | -14.69% | 40/40 |
| 1 | 131072 | 40 | 1.0 | 30.16 (26.29–35.12) | 56.44 (53.42–61.10) | -46.57% | 40/40 |
| 4 | 131072 | 40 | 1.0 | 33.02 (29.52–36.45) | 61.49 (59.21–66.40) | -46.30% | 40/40 |
| 1 | 151936 | 20 | 0.95 | 52.22 (48.75–58.98) | 95.48 (91.90–103.25) | -45.31% | 40/40 |
| 1 | 201024 | 20 | 0.95 | 60.29 (57.10–69.01) | 113.59 (108.79–122.57) | -46.93% | 40/40 |
| 1 | 248320 | 20 | 0.95 | 67.21 (65.01–72.34) | 152.59 (150.53–155.50) | -55.95% | 40/40 |

Reproduce a row using `uv run metalinfer tune --op merge --case ROWS VOCAB K P --lock /tmp/enginetailor-metal.lock`.
The profile records timestamps and all raw samples. The selection policy
requires a median time reduction of at least 5% and at least 30 wins in 40 pairs.
