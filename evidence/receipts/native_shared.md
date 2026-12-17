# Native Metal BF16 preparation with shared weights

Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, rustc 1.100.0 (0ef1bc386 2026-11-09).
Each call prepares 4 synthetic gate and up pairs with shape [3584, 1024].
One in every 97 groups uses raw BF16. The candidate retains 44269568 additional bytes and the baseline 45563904 bytes, excluding original weights. Only the candidate requires those matrices to remain frozen and resident.
The baseline uses PreparedBf16::prepare_many with independent compact fallback banks. The candidate uses SharedBf16::prepare_many with byte descriptors and retained sources.
Each arm averages 3 calls per pair. All encoded bytes, raw group markers and source bindings checked against the independent GPU preparation, which also matched host preparation.

[Raw samples](native_shared.json) · source SHA-256 `97c9c5baa5373fbdd6e8b9d6b559e8711b0e73569b5af835ca444d17462bd347`.

| Clock | Baseline µs | Candidate µs | Median change | Wins | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| shared | 1655.89 | 1180.32 | -28.72% | 40/40 | candidate |

- Host wall time to prepare all projections from the same resident BF16 matrices, including allocation, encoding, submission and synchronization. Excludes upload, projection evaluation and release of prepared objects.
