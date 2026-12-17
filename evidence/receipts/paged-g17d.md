# Split KV against one-pass paged attention

Apple M5 Ultra (`applegpu_g17d`), macOS 27.2.1, MLX `0.32.5`.
[Raw samples](paged-g17d.json) · source SHA-256 `73f453b9547f6ca58e95eb91263752a6e00b7609ece7ac8511202fc4d6a9e1b6`.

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
| 1 | 8 / 2 | 256 | 8192 | 32 | 50.88 (48.25–55.80) | 29.78 (27.54–33.76) | -41.47% | 40/40 | 258 |
| 1 | 16 / 8 | 128 | 8192 | 16 | 47.65 (45.38–49.89) | 33.71 (31.78–35.53) | -29.27% | 40/40 | 130 |
| 1 | 48 / 8 | 128 | 8192 | 16 | 99.70 (85.71–111.57) | 53.88 (51.51–63.19) | -45.96% | 40/40 | 390 |
| 4 | 32 / 4 | 128 | 2048 | 8 | 53.09 (50.17–60.12) | 35.01 (32.72–38.94) | -34.05% | 40/40 | 520 |

Reproduce from the repository root with `uv run metalinfer tune --op paged --lock /tmp/enginetailor-metal.lock`.
Append `--case B HQ HKV D L SPLITS` to run a single row.
