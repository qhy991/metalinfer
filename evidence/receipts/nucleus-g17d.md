# Uncapped top-p sampling on synthetic scores

[Raw paired samples](nucleus-g17d.json) on Apple M5 Ultra (`applegpu_g17d`),
macOS 27.2.1, MLX 0.32.5. Source SHA-256 `81c29a131e8f201aac490d13ddd424b97f4ae4c4db331231ccb3f65451c178b5`.
Each row records one run of 40 alternating AB/BA pairs under both Metal
locks. Each input is a single row of normal scores (MLX seed 14). In the
peaked case, add 24, 23, 22 and 21 to the first four scores before casting.
Both arms use `sample_topkp_gpu`, sampler seed 42 and position 100.

The baseline promotes scores to FP32, uses stable MLX sorting and samples
in score order. The candidate uses stable byte passes on the original
dtype, followed by parallel scoring. Every run checked all ordered IDs,
the FP32 maximum and denominator, and the sampled IDs for seeds 32 to 63.
See [checkpoint measurements](../checkpoints.md#uncapped-top-p-sampling)
for real log-probability rows and warm generation requests.

Medians include dispatch, temporary allocations and one `mx.eval` over
32 queued calls, amortized per call. They exclude input generation,
compilation, parity checks, warmup and host token readback. See the JSON
for the queue depth, observed ranges, timestamps and all samples.
A series qualifies with at least 30 wins and a median time reduction
of at least 5%. Automatic selection requires both distributions to qualify.

## p=0.95, temperature 1.0

| Vocabulary | Type | Input | Full µs | Radix µs | Change | Wins |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 130560 | bf16 | normal | 475.85 | 79.10 | -83.38% | 40/40 |
| 130560 | bf16 | peaked | 243.31 | 79.63 | -67.27% | 40/40 |
| 130560 | f16 | normal | 476.15 | 79.99 | -83.20% | 40/40 |
| 130560 | f16 | peaked | 244.63 | 80.44 | -67.12% | 40/40 |
| 130560 | f32 | normal | 478.24 | 116.07 | -75.73% | 40/40 |
| 130560 | f32 | peaked | 249.22 | 117.04 | -53.04% | 40/40 |
| 151936 | bf16 | normal | 593.66 | 89.98 | -84.84% | 40/40 |
| 151936 | bf16 | peaked | 314.31 | 90.55 | -71.19% | 40/40 |
| 151936 | f16 | normal | 595.31 | 90.61 | -84.78% | 40/40 |
| 151936 | f16 | peaked | 335.05 | 119.08 | -64.46% | 40/40 |
| 151936 | f32 | normal | 594.63 | 131.65 | -77.86% | 40/40 |
| 151936 | f32 | peaked | 317.23 | 140.03 | -55.86% | 40/40 |
| 201024 | bf16 | normal | 778.38 | 110.69 | -85.78% | 40/40 |
| 201024 | bf16 | peaked | 384.61 | 110.75 | -71.20% | 40/40 |
| 201024 | f16 | normal | 779.10 | 111.66 | -85.67% | 40/40 |
| 201024 | f16 | peaked | 385.52 | 111.48 | -71.08% | 40/40 |
| 201024 | f32 | normal | 764.77 | 162.81 | -78.71% | 40/40 |
| 201024 | f32 | peaked | 401.34 | 177.70 | -55.72% | 40/40 |
| 248100 | bf16 | normal | 958.21 | 126.14 | -86.84% | 40/40 |
| 248100 | bf16 | peaked | 457.76 | 127.61 | -72.12% | 40/40 |
| 248100 | f16 | normal | 971.11 | 132.29 | -86.38% | 40/40 |
| 248100 | f16 | peaked | 485.21 | 150.33 | -69.02% | 40/40 |
| 248100 | f32 | normal | 937.72 | 190.84 | -79.65% | 40/40 |
| 248100 | f32 | peaked | 475.60 | 208.23 | -56.22% | 40/40 |
| 248320 | bf16 | normal | 963.36 | 129.02 | -86.61% | 40/40 |
| 248320 | bf16 | peaked | 485.78 | 146.40 | -69.86% | 40/40 |
| 248320 | f16 | normal | 961.41 | 128.09 | -86.68% | 40/40 |
| 248320 | f16 | peaked | 478.78 | 148.85 | -68.91% | 40/40 |
| 248320 | f32 | normal | 943.27 | 190.55 | -79.80% | 40/40 |
| 248320 | f32 | peaked | 471.97 | 207.71 | -55.99% | 40/40 |

## p=0.9, temperature 0.7

| Vocabulary | Type | Input | Full µs | Radix µs | Change | Wins |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 130560 | bf16 | normal | 390.08 | 78.76 | -79.81% | 40/40 |
| 130560 | bf16 | peaked | 242.77 | 79.01 | -67.46% | 40/40 |
| 130560 | f16 | normal | 393.34 | 80.41 | -79.56% | 40/40 |
| 130560 | f16 | peaked | 240.57 | 78.89 | -67.21% | 40/40 |
| 130560 | f32 | normal | 396.68 | 116.31 | -70.68% | 40/40 |
| 130560 | f32 | peaked | 251.06 | 118.37 | -52.85% | 40/40 |
| 151936 | bf16 | normal | 492.81 | 90.70 | -81.59% | 40/40 |
| 151936 | bf16 | peaked | 310.00 | 89.59 | -71.10% | 40/40 |
| 151936 | f16 | normal | 485.88 | 89.92 | -81.49% | 40/40 |
| 151936 | f16 | peaked | 334.29 | 110.97 | -66.80% | 40/40 |
| 151936 | f32 | normal | 500.99 | 156.70 | -68.72% | 40/40 |
| 151936 | f32 | peaked | 314.54 | 135.54 | -56.91% | 40/40 |
| 201024 | bf16 | normal | 640.90 | 113.14 | -82.35% | 40/40 |
| 201024 | bf16 | peaked | 387.22 | 111.44 | -71.22% | 40/40 |
| 201024 | f16 | normal | 670.05 | 149.93 | -77.62% | 40/40 |
| 201024 | f16 | peaked | 387.68 | 113.44 | -70.74% | 40/40 |
| 201024 | f32 | normal | 623.46 | 163.73 | -73.74% | 40/40 |
| 201024 | f32 | peaked | 401.91 | 175.00 | -56.46% | 40/40 |
| 248100 | bf16 | normal | 798.91 | 151.22 | -81.07% | 40/40 |
| 248100 | bf16 | peaked | 483.63 | 145.84 | -69.85% | 40/40 |
| 248100 | f16 | normal | 767.62 | 127.24 | -83.42% | 40/40 |
| 248100 | f16 | peaked | 481.42 | 144.56 | -69.97% | 40/40 |
| 248100 | f32 | normal | 778.63 | 207.46 | -73.36% | 40/40 |
| 248100 | f32 | peaked | 469.81 | 204.59 | -56.45% | 40/40 |
| 248320 | bf16 | normal | 794.60 | 145.17 | -81.73% | 40/40 |
| 248320 | bf16 | peaked | 486.26 | 152.17 | -68.71% | 40/40 |
| 248320 | f16 | normal | 796.75 | 143.99 | -81.93% | 40/40 |
| 248320 | f16 | peaked | 455.78 | 127.39 | -72.05% | 40/40 |
| 248320 | f32 | normal | 779.52 | 211.59 | -72.86% | 40/40 |
| 248320 | f32 | peaked | 443.89 | 188.85 | -57.46% | 40/40 |

## p=0.95, temperature 0.6

| Vocabulary | Type | Input | Full µs | Radix µs | Change | Wins |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 130560 | bf16 | normal | 404.80 | 78.81 | -80.53% | 40/40 |
| 130560 | bf16 | peaked | 241.81 | 79.19 | -67.25% | 40/40 |
| 130560 | f16 | normal | 401.72 | 79.32 | -80.26% | 40/40 |
| 130560 | f16 | peaked | 251.81 | 95.42 | -62.11% | 40/40 |
| 130560 | f32 | normal | 406.70 | 115.97 | -71.49% | 40/40 |
| 130560 | f32 | peaked | 255.50 | 141.91 | -44.46% | 40/40 |
| 151936 | bf16 | normal | 532.22 | 119.76 | -77.50% | 40/40 |
| 151936 | bf16 | peaked | 311.60 | 89.63 | -71.23% | 40/40 |
| 151936 | f16 | normal | 505.95 | 91.25 | -81.96% | 40/40 |
| 151936 | f16 | peaked | 311.86 | 91.08 | -70.79% | 40/40 |
| 151936 | f32 | normal | 500.99 | 132.02 | -73.65% | 40/40 |
| 151936 | f32 | peaked | 311.98 | 133.00 | -57.37% | 40/40 |
| 201024 | bf16 | normal | 648.26 | 109.35 | -83.13% | 40/40 |
| 201024 | bf16 | peaked | 385.85 | 110.85 | -71.27% | 40/40 |
| 201024 | f16 | normal | 658.71 | 111.73 | -83.04% | 40/40 |
| 201024 | f16 | peaked | 385.48 | 111.38 | -71.11% | 40/40 |
| 201024 | f32 | normal | 647.25 | 163.41 | -74.75% | 40/40 |
| 201024 | f32 | peaked | 378.73 | 162.59 | -57.07% | 40/40 |
| 248100 | bf16 | normal | 799.91 | 127.30 | -84.09% | 40/40 |
| 248100 | bf16 | peaked | 455.82 | 126.73 | -72.20% | 40/40 |
| 248100 | f16 | normal | 830.38 | 161.81 | -80.51% | 40/40 |
| 248100 | f16 | peaked | 455.44 | 128.09 | -71.88% | 40/40 |
| 248100 | f32 | normal | 788.61 | 189.07 | -76.02% | 40/40 |
| 248100 | f32 | peaked | 474.50 | 210.60 | -55.62% | 40/40 |
| 248320 | bf16 | normal | 821.54 | 150.37 | -81.70% | 40/40 |
| 248320 | bf16 | peaked | 477.66 | 147.96 | -69.02% | 40/40 |
| 248320 | f16 | normal | 798.67 | 128.55 | -83.90% | 40/40 |
| 248320 | f16 | peaked | 464.68 | 132.12 | -71.57% | 40/40 |
| 248320 | f32 | normal | 799.91 | 194.66 | -75.67% | 40/40 |
| 248320 | f32 | peaked | 471.10 | 204.17 | -56.66% | 40/40 |

Reproduce one row with
`uv run metalinfer tune --op nucleus --case 1 151936 f32 0.95 1.0 peaked --lock /tmp/enginetailor-metal.lock`.
Replace the vocabulary size, dtype, top-p, temperature and input pattern
with the desired settings.
