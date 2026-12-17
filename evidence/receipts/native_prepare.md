# Native Metal BF16 preparation

Apple M5 Ultra (`applegpu_g17d`), Darwin 27.2.1, rustc 1.100.0 (0ef1bc386 2026-11-09).
Each call prepares 4 synthetic gate and up pairs with shape [3584, 1024].
One in every 97 groups uses raw BF16. Both arms retain 45563904 bytes.
The baseline uses LosslessBf16::new and upload from loaded host weights. The candidate uses PreparedBf16::prepare_many from loaded Metal tensors.
Each arm averages 3 calls per pair. All descriptors, raw BF16 groups, sign and mantissa bytes and exponent offsets match.

[Raw samples](native_prepare.json) · source SHA-256 `0b4faa09bdb1877cdc7c147a40377018b47495b6615c525ea9628dac1e88f957`.

| Clock | Baseline µs | Candidate µs | Median change | Wins | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| prepare | 13283.08 | 2132.70 | -83.94% | 40/40 | candidate |

- Host wall time to produce all four Metal bindings for each pair, including allocation and synchronization. Both arms start with the same weights already resident in their native format. Excludes source upload, compilation, inference and release of the resulting buffers.
