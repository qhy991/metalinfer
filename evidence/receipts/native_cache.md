# Native Metal pipeline cache hits

Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, rustc 1.100.0 (0ef1bc386 2026-11-09).
Each arm resolves 2048 cached launches, alternating block FP8 SwiGLU and down.
The caller reuses the same two specs and buffers with eight rows, eight routes,
2048 input columns and 512 intermediate columns. No model inference is timed.
The baseline uses the launcher from `4a7d98f9a12cd536d3876e5f2056d93c888aaa20` with the current wrapper.
The candidate checks the full source and binding signature in a specialization bucket.
Each arm averages 1 calls per pair. Both cached launches produced bit-identical, finite nonzero BF16 outputs before timing.

[Raw samples](native_cache.json) · source SHA-256 `9010ddf72e80c27648518573d70e93fa719b1435bee46dd4df5fb7d6e67d7aed`.

| Clock | Baseline µs | Candidate µs | Median change | Wins | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| cache | 10240.25 | 545.40 | -94.67% | 40/40 | candidate |

- Host wall time for 2048 Launcher::compile hits alternating two expert specs. Includes dropping each returned launch. Excludes compiling pipelines, allocating tensors, encoding and GPU work.
