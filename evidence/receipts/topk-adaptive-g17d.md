# Bounded token selection vs stable full sorting

[Raw paired samples](topk-adaptive-g17d.json) on Apple M5 Ultra (`applegpu_g17d`),
macOS 27.2.1, MLX 0.32.5. Source SHA-256 `802305f0d186948031cc71182172967ef81b8d89db12386dc1ac2474c5d7e040`.
Each row records one run of 40 alternating AB/BA pairs under both Metal
locks. Every run uses the same one-row FP32 normal input (MLX seed 14),
temperature 0.7, sampler seed 42 and position 100 for both arms.

Both arms use `sample_topkp_gpu`. The baseline sorts the entire row by
score. The candidate selects up to 64 tokens per 2048-logit block, then
merges up to 8192 candidates. For p below one, it computes probability
mass in parallel and rechecks close cutoffs. For p equal to one it skips
normalization. The ordered top-k and sampled IDs matched the reference
before timing. Results describe the sampler alone on synthetic scores.

Medians include dispatch, temporary allocations and one `mx.eval` over
32 queued calls, amortized per call. They exclude input generation,
compilation, parity checks, warmup and host token readback. See the JSON
for the queue depth, observed ranges, timestamps and all samples.

| Vocabulary | k | p | Mode | Full µs | Candidate µs | Change | Wins |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 130560 | 20 | 0.9 | parallel | 249.69 | 18.36 | -92.65% | 40/40 |
| 130560 | 20 | 1.0 | fused | 82.59 | 13.69 | -83.43% | 40/40 |
| 130560 | 40 | 0.9 | parallel | 248.03 | 18.32 | -92.61% | 40/40 |
| 130560 | 40 | 0.95 | parallel | 247.37 | 17.80 | -92.81% | 40/40 |
| 130560 | 40 | 1.0 | fused | 82.85 | 14.32 | -82.72% | 40/40 |
| 130560 | 50 | 0.9 | parallel | 249.14 | 18.60 | -92.53% | 40/40 |
| 130560 | 50 | 0.95 | parallel | 248.25 | 19.72 | -92.06% | 40/40 |
| 130560 | 50 | 1.0 | fused | 90.89 | 20.43 | -77.52% | 40/40 |
| 130560 | 64 | 0.9 | parallel | 247.99 | 18.80 | -92.42% | 40/40 |
| 130560 | 64 | 0.95 | parallel | 248.28 | 18.57 | -92.52% | 40/40 |
| 130560 | 64 | 1.0 | fused | 82.78 | 14.86 | -82.05% | 40/40 |
| 151936 | 20 | 0.9 | parallel | 305.15 | 18.82 | -93.83% | 40/40 |
| 151936 | 20 | 1.0 | fused | 89.08 | 14.72 | -83.48% | 40/40 |
| 151936 | 40 | 0.9 | parallel | 305.28 | 18.61 | -93.90% | 40/40 |
| 151936 | 40 | 0.95 | parallel | 304.70 | 18.91 | -93.79% | 40/40 |
| 151936 | 40 | 1.0 | fused | 87.28 | 14.20 | -83.73% | 40/40 |
| 151936 | 50 | 0.9 | parallel | 303.92 | 18.56 | -93.89% | 40/40 |
| 151936 | 50 | 0.95 | parallel | 306.20 | 17.97 | -94.13% | 40/40 |
| 151936 | 50 | 1.0 | fused | 88.16 | 14.24 | -83.84% | 40/40 |
| 151936 | 64 | 0.9 | parallel | 307.53 | 18.59 | -93.96% | 40/40 |
| 151936 | 64 | 0.95 | parallel | 308.58 | 18.09 | -94.14% | 40/40 |
| 151936 | 64 | 1.0 | fused | 88.71 | 15.29 | -82.77% | 40/40 |
| 201024 | 20 | 0.9 | parallel | 382.15 | 19.23 | -94.97% | 40/40 |
| 201024 | 20 | 1.0 | fused | 93.84 | 14.67 | -84.36% | 40/40 |
| 201024 | 40 | 0.9 | parallel | 380.73 | 20.55 | -94.60% | 40/40 |
| 201024 | 40 | 0.95 | parallel | 382.04 | 20.54 | -94.62% | 40/40 |
| 201024 | 40 | 1.0 | fused | 93.22 | 14.58 | -84.36% | 40/40 |
| 201024 | 50 | 0.9 | parallel | 379.87 | 21.92 | -94.23% | 40/40 |
| 201024 | 50 | 0.95 | parallel | 374.40 | 19.03 | -94.92% | 40/40 |
| 201024 | 50 | 1.0 | fused | 93.13 | 14.47 | -84.46% | 40/40 |
| 201024 | 64 | 0.9 | parallel | 380.04 | 19.52 | -94.86% | 40/40 |
| 201024 | 64 | 0.95 | parallel | 375.75 | 19.67 | -94.77% | 40/40 |
| 201024 | 64 | 1.0 | fused | 93.51 | 15.29 | -83.65% | 40/40 |
| 248100 | 20 | 0.9 | parallel | 454.76 | 20.20 | -95.56% | 40/40 |
| 248100 | 20 | 1.0 | fused | 101.61 | 16.40 | -83.86% | 40/40 |
| 248100 | 40 | 0.9 | parallel | 444.83 | 19.81 | -95.55% | 40/40 |
| 248100 | 40 | 0.95 | parallel | 443.59 | 20.50 | -95.38% | 40/40 |
| 248100 | 40 | 1.0 | fused | 100.53 | 15.32 | -84.76% | 40/40 |
| 248100 | 50 | 0.9 | parallel | 444.68 | 19.81 | -95.54% | 40/40 |
| 248100 | 50 | 0.95 | parallel | 452.67 | 20.17 | -95.54% | 40/40 |
| 248100 | 50 | 1.0 | fused | 102.70 | 15.71 | -84.70% | 40/40 |
| 248100 | 64 | 0.9 | parallel | 447.53 | 20.27 | -95.47% | 40/40 |
| 248100 | 64 | 0.95 | parallel | 448.07 | 20.61 | -95.40% | 40/40 |
| 248100 | 64 | 1.0 | fused | 100.73 | 14.88 | -85.23% | 40/40 |
| 248320 | 20 | 0.9 | parallel | 449.09 | 19.83 | -95.58% | 40/40 |
| 248320 | 20 | 1.0 | fused | 100.57 | 15.65 | -84.43% | 40/40 |
| 248320 | 40 | 0.9 | parallel | 443.80 | 19.61 | -95.58% | 40/40 |
| 248320 | 40 | 0.95 | parallel | 452.86 | 20.36 | -95.50% | 40/40 |
| 248320 | 40 | 1.0 | fused | 100.70 | 14.71 | -85.39% | 40/40 |
| 248320 | 50 | 0.9 | parallel | 446.64 | 20.08 | -95.51% | 40/40 |
| 248320 | 50 | 0.95 | parallel | 444.63 | 20.12 | -95.47% | 40/40 |
| 248320 | 50 | 1.0 | fused | 100.81 | 15.45 | -84.67% | 40/40 |
| 248320 | 64 | 0.9 | parallel | 444.18 | 20.26 | -95.44% | 40/40 |
| 248320 | 64 | 0.95 | parallel | 444.90 | 20.30 | -95.44% | 40/40 |
| 248320 | 64 | 1.0 | fused | 101.04 | 15.70 | -84.46% | 40/40 |

Reproduce a row with
`uv run metalinfer tune --op adaptive --case 1 VOCAB K P --lock /tmp/enginetailor-metal.lock`.
The dispatch threshold requires at least 30 wins and a median time
reduction of 5% or more. For k=20, p=0.95 see the
[parallel-mass](topk-mass-g17d.md) and [OCR](topk-ocr-g17d.md) receipts.
