# Native Metal command encoding

Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, rustc 1.100.0 (0ef1bc386 2026-11-09).
Each buffer runs 64 dependent BF16 add and RMSNorm stages at width 2048.
Both arms use the same compiled launches and tensors. The baseline opens one encoder per
dispatch. The candidate reuses one serial compute encoder for the whole buffer.
Each arm averages 12 buffers per pair. Final sums and normalized BF16 outputs match bit for bit.

[Raw samples](native_batch.json) · source SHA-256 `0eee1398e6931a3c8afc17a783470fc43d3d8faeb9c9c7056ed47afe57bd0760`.

| Clock | Baseline µs | Candidate µs | Median change | Wins | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| encode | 43.46 | 26.94 | -38.03% | 40/40 | candidate |
| wall | 411.08 | 394.25 | -4.09% | 39/40 | inconclusive |
| gpu | 224.41 | 224.60 | +0.09% | 20/40 | inconclusive |

- Host wall time from command buffer creation through the last endEncoding. Mean us per buffer, excluding compilation and tensor allocation.
- Host wall time from command buffer creation through submit, wait and timestamp read. Mean us per buffer, excluding compilation and tensor allocation.
- GPUStartTime to GPUEndTime for the same command buffer. Mean us per buffer, excluding compilation and tensor allocation.
