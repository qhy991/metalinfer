# Native Metal buffer bindings for Gated DeltaNet

Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, rustc 1.100.0 (0ef1bc386 2026-11-09).
Each command buffer runs 64 dependent BF16 Gated DeltaNet decode steps
on 16 heads of width 128, with 11 inputs and 3 outputs per dispatch.
Both arms start from the same synthetic inputs and alternate two state buffers.
The baseline uses one serial encoder with per-dispatch checks and individual buffer bindings. The candidate uses one serial encoder with prevalidated buffer lists.
The candidate calls Launch::bind once per fixed dispatch before timing.
Each arm averages 12 calls per pair. Both output banks match bit for bit, including BF16 history and FP32 recurrent state.

[Raw samples](native_bindings.json) · source SHA-256 `ff33578938c6f624510d65a29346a86bf641252f708160ba1249486fc67fb37a`.

| Clock | Baseline µs | Candidate µs | Median change | Wins | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| encode | 22.94 | 19.82 | -13.57% | 38/40 | candidate |
| wall | 976.61 | 970.91 | -0.58% | 26/40 | inconclusive |
| gpu | 791.72 | 791.15 | -0.07% | 22/40 | inconclusive |

- Host wall time from command buffer creation through the last endEncoding. Mean us per buffer, excluding compilation and tensor allocation.
- Host wall time from command buffer creation through submit, wait and timestamp read. Mean us per buffer, excluding compilation and tensor allocation.
- GPUStartTime to GPUEndTime for the same command buffer. Mean us per buffer, excluding compilation and tensor allocation.
