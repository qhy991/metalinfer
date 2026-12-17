# Parallel probability mass for top-k and top-p

[Raw paired samples](topk-mass-g17d.json) from Apple M5 Ultra (`applegpu_g17d`),
macOS 27.2.1, MLX 0.32.5. Each row has 40 alternating AB/BA pairs under
both Metal locks. Source SHA-256 `a45950a4735e053d9d3d2bcb308b61efd3038040177b3aae1cd40658dbc46dab`.

Both arms call `sample_topkp_gpu` on normal FP32 logits (MLX seed 14)
with p=0.95, temperature 0.7, sampling seed 42 and position 100. The
ordered prefix matched stable sorting. The sampled IDs matched the host
sampler. Each median includes dispatch, allocation and one evaluation for
eight queued calls, divided by eight. Input generation, compilation,
parity checks, warmup and token readback are excluded. For model logits
see [checkpoint sampling](../checkpoints.md#sampling).

The parallel path accumulates eight independent partial masses per 2048
logits and recomputes a full row in the reference order if a prefix is
near the cutoff. The fused path uses a separate full-row statistics pass.
The last two rows check the earlier selection options at V=130560.
The 4 × 16384 case keeps the fused path because the new strategy was
inconclusive. Each change below compares only the arms on that line.

| Rows | V | k | Tuning case | Baseline µs | Candidate µs | Change | Wins |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4 | 16384 | 40 | mass | fused 32.09 | parallel 31.89 | -0.63% | 28/40 |
| 1 | 131072 | 40 | mass | fused 50.88 | parallel 32.96 | -35.23% | 40/40 |
| 4 | 131072 | 40 | mass | fused 49.07 | parallel 35.56 | -27.54% | 40/40 |
| 1 | 151936 | 20 | mass | fused 50.22 | parallel 31.02 | -38.23% | 40/40 |
| 1 | 201024 | 20 | mass | fused 60.94 | parallel 33.62 | -44.84% | 40/40 |
| 1 | 248320 | 20 | mass | fused 66.72 | parallel 34.22 | -48.71% | 40/40 |
| 1 | 130560 | 20 | mass | fused 50.32 | parallel 32.16 | -36.08% | 40/40 |
| 1 | 130560 | 20 | topk | full 314.44 | blocked 88.80 | -71.76% | 40/40 |
| 1 | 130560 | 20 | merge | blocked 88.11 | fused 52.02 | -40.96% | 40/40 |

To reproduce a row, pass the tuning case and shape to
`uv run metalinfer tune --op mass --case 1 248320 20 0.95 --lock /tmp/enginetailor-metal.lock`.
