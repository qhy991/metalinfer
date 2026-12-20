# Bounded sampling and full sorting on Apple M4

Apple M4 (`applegpu_g16g`), macOS 27.0.1, MLX 0.32.5. [Raw pairs](topk-adaptive-g16g.json).
Python and kernel source SHA-256 `b7dce96b37d9e94b525e3890ea55e483c78650b2e9e471e65505daa1149ab307`.

The baseline performs a stable sort of the full row. The candidate keeps
the best k logits per 2048 entries and merges those candidates.
At p=0.95 it computes the probability mass in parallel. At p=1 it skips that work.
Each case checks ordered top-k IDs and the sampled token against the reference.
Inputs are one row of synthetic FP32 logits, normal seed 14, temperature 0.7.
The sampler uses seed 42 and position 100. Distribution and temperature can
affect the time spent refining a probability cutoff.

Each row is a separate set of 40 pairs alternating AB and BA under both Metal locks.
The host timer includes dispatch, scratch allocation and one `mx.eval` for 32 queued calls.
Times are per-call medians and ranges in microseconds. Compilation and warmup are excluded.
These are isolated operators. The two arms in each row share the same inputs.
Each row retains its own timestamp. The profile timestamp marks the last included run.

Later attempts to repeat isolated sampling failed the latency stability check,
including after waking the display and putting it back to sleep. Those runs
were discarded. Treat these rows as evidence for the dispatch choices only.
The 131072-logit sweep is incomplete and keeps full sorting. For a measurement
that includes vocabulary projection, see [the public auto path](auto-g16g.md).

| V | k | p | Selection | Baseline µs | Candidate µs | Median change | Wins | Recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 130560 | 20 | 0.95 | parallel | 292.39 (287.13–301.31) | 23.92 (22.45–29.55) | -91.82% | 40/40 | candidate |
| 130560 | 20 | 1.0 | fused | 206.98 (204.09–210.34) | 20.86 (20.00–23.70) | -89.92% | 40/40 | candidate |
| 130560 | 40 | 0.95 | parallel | 290.58 (288.43–304.60) | 24.06 (23.22–30.07) | -91.72% | 40/40 | candidate |
| 130560 | 64 | 0.95 | parallel | 292.06 (288.81–298.34) | 25.20 (24.25–30.16) | -91.37% | 40/40 | candidate |
| 131072 | 20 | 0.95 | parallel | 293.37 (289.26–298.37) | 24.36 (22.99–28.92) | -91.70% | 40/40 | candidate |
| 131072 | 40 | 0.95 | parallel | 293.15 (289.48–305.20) | 24.81 (23.86–34.46) | -91.54% | 40/40 | candidate |
| 151936 | 20 | 0.95 | parallel | 378.28 (374.18–384.10) | 25.54 (24.23–30.97) | -93.25% | 40/40 | candidate |
| 151936 | 20 | 1.0 | fused | 252.22 (249.35–255.89) | 22.70 (21.60–27.51) | -91.00% | 40/40 | candidate |
| 151936 | 40 | 0.95 | parallel | 378.44 (371.75–384.07) | 27.04 (24.88–34.88) | -92.86% | 40/40 | candidate |
| 151936 | 64 | 0.95 | parallel | 378.02 (374.20–382.48) | 26.75 (24.66–32.86) | -92.92% | 40/40 | candidate |
| 248320 | 20 | 0.95 | parallel | 646.30 (639.97–674.34) | 32.77 (31.44–39.47) | -94.93% | 40/40 | candidate |
| 248320 | 20 | 1.0 | fused | 412.22 (406.65–426.30) | 29.05 (27.84–32.85) | -92.95% | 40/40 | candidate |
| 248320 | 40 | 0.95 | parallel | 646.42 (641.17–663.16) | 34.40 (32.91–38.80) | -94.68% | 40/40 | candidate |
| 248320 | 64 | 0.95 | parallel | 649.91 (642.36–664.00) | 34.96 (32.83–42.84) | -94.62% | 40/40 | candidate |

Reproduce one row from the repository root.

```bash
uv run --locked metalinfer tune --op adaptive --case 1 151936 40 0.95 --lock /tmp/enginetailor-metal.lock
```
