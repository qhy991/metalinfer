# Sampling at vocabulary size 248100

[Paired samples](topk-ocr-g17d.json) on Apple M5 Ultra
(`applegpu_g17d`), macOS 27.2.1, MLX 0.32.5.
Source SHA-256 `8187deb7dc2da202e3a91c0f262721dc6d4a54141a78e301af253fabf92f4838`.

One row of 248100 synthetic normal FP32 logits (MLX seed 14), k=20,
p=0.95, T=0.7, sampling seed 42 and position 100. This is the vocabulary
size of MiniCPM-OCR-1.0. All four strategies use MetalInfer. Each row
measures a separate comparison over 40 alternating AB/BA pairs. Candidate
order matched stable sorting and the tokens matched host sampling.
Times include dispatch, allocations and one `mx.eval` for eight queued
calls, divided by eight. Input creation, compilation, warmup and host
token readback are excluded.

| Tuning case | Baseline µs | Candidate µs | Median change | Wins |
| --- | ---: | ---: | ---: | ---: |
| topk | full 523.14 | blocked 154.78 | -70.41% | 40/40 |
| merge | blocked 152.80 | fused 67.67 | -55.71% | 40/40 |
| mass | fused 66.99 | parallel 34.12 | -49.07% | 40/40 |

Use `uv run metalinfer tune --op mass --case 1 248100 20 0.95 --lock /tmp/enginetailor-metal.lock`
or substitute another tuning case from the table. See
[real checkpoint logits](../checkpoints.md#sampling) for a separate comparison.
