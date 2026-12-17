# Split KV at different table capacities

Apple M5 Ultra (`applegpu_g17d`), macOS 27.2.1, MLX `0.32.5`.
[Raw samples](paged-lengths-g17d.json) · source SHA-256 `73f453b9547f6ca58e95eb91263752a6e00b7609ece7ac8511202fc4d6a9e1b6`.

Each row compares split KV against metalinfer.paged_attention_decode (splits=1). The two arms alternate AB and BA for 40 pairs.
Each sample times dispatch, allocation and one `mx.eval` for twelve queued calls, divided by twelve.
Page allocation, seeding, mask construction, compilation and warmup are outside the timed interval.
Both arms start with the same non-contiguous physical pages. The operator reads KV in place.
A separate dense gather and MLX SDPA check covers both dispatches before timing.
These are operator measurements. MLX-LM's standard cache has a different layout.

All rows use BF16, 16 tokens per page, and synthetic data (seed 29).
A batch of four uses lengths `L, L-37, L-113, L-5`.
Times give medians and observed ranges in microseconds. Scratch is the extra FP32 split buffer.

| B | Hq / Hkv | D | L | Splits | Baseline µs | Split µs | Delta | Wins | Scratch KiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 / 2 | 256 | 128 | 32 | 16.55 (14.27–19.16) | 18.61 (16.75–20.27) | +12.42% | 1/40 | 258 |
| 1 | 8 / 2 | 256 | 2048 | 16 | 24.78 (23.24–25.73) | 21.04 (19.30–23.45) | -15.10% | 40/40 | 129 |
| 1 | 16 / 8 | 128 | 2048 | 8 | 23.82 (22.03–25.03) | 21.53 (19.21–22.74) | -9.60% | 40/40 | 65 |
| 1 | 8 / 2 | 256 | 16384 | 32 | 89.14 (84.66–96.04) | 52.51 (47.12–61.99) | -41.09% | 40/40 | 258 |
| 1 | 16 / 8 | 128 | 16384 | 16 | 81.56 (79.45–88.20) | 49.51 (45.72–58.22) | -39.30% | 40/40 | 130 |
| 4 | 32 / 4 | 128 | 8192 | 16 | 208.26 (203.06–227.84) | 82.86 (79.22–97.58) | -60.21% | 40/40 | 1040 |

Each row was run separately. Reproduce from the repository root with `uv run metalinfer tune --op paged --lock /tmp/enginetailor-metal.lock`.
Append `--case B HQ HKV D L SPLITS` using the exact values from the row.
The 128-token control favors the single-pass implementation.
