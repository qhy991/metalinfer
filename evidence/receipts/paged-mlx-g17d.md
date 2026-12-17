# Split KV against stock MLX gather and attention

Apple M5 Ultra (`applegpu_g17d`), macOS 27.2.1, MLX `0.32.5`.
[Raw samples](paged-mlx-g17d.json) · source SHA-256 `73f453b9547f6ca58e95eb91263752a6e00b7609ece7ac8511202fc4d6a9e1b6`.

Each row compares split KV against MLX stock (block-table KV gather + transpose + mx.fast.scaled_dot_product_attention). The two arms alternate AB and BA for 40 pairs.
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
| 1 | 8 / 2 | 256 | 8192 | 32 | 68.27 (64.84–73.51) | 30.86 (27.67–32.74) | -54.80% | 40/40 | 258 |
| 1 | 16 / 8 | 128 | 8192 | 16 | 100.07 (97.35–108.32) | 36.91 (32.65–44.93) | -63.12% | 40/40 | 130 |
| 1 | 48 / 8 | 128 | 8192 | 16 | 101.31 (97.76–106.07) | 54.98 (51.77–61.44) | -45.73% | 40/40 | 390 |
| 4 | 32 / 4 | 128 | 2048 | 8 | 104.43 (100.77–108.97) | 36.21 (32.57–40.10) | -65.33% | 40/40 | 520 |

Reproduce from the repository root with `uv run metalinfer tune --op paged-mlx --lock /tmp/enginetailor-metal.lock`.
Append `--case B HQ HKV D L SPLITS` to run a single row.
