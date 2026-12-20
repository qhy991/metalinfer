# Split KV and single-pass paged attention on Apple M4

Apple M4 (`applegpu_g16g`), macOS 27.0.1, MLX 0.32.5. [Raw pairs](paged-g16g.json).
Python and kernel source SHA-256 `b7dce96b37d9e94b525e3890ea55e483c78650b2e9e471e65505daa1149ab307`.

The baseline uses one pass over resident KV pages. Split KV reuses keys
and values across query heads, then merges FP32 partials in a second pass.
Each row includes a correctness check against gathered MLX SDPA.
Inputs are synthetic BF16 values with seed 29 and 16 tokens per page.
For batch four, the lengths are L, L−37, L−113 and L−5.
The extra buffer uses 4 × B × Hq × splits × (D + 2) bytes.
The table includes alternative partition counts, including slower choices.
See [device.py](../../python/metalinfer/device.py) for the enabled layouts.
Runs that failed the idle or latency stability checks were discarded.
For example, the 16384-token case with 8 query heads, 2 KV heads and
D=256 remains on one pass. At 8192 tokens with that head layout, splitting
32 ways lost all 40 pairs against one pass. Auto uses four partitions there.

Each row is a separate set of 40 pairs alternating AB and BA under both Metal locks.
The host timer includes dispatch, scratch allocation and one `mx.eval` for 12 queued calls.
Times are per-call medians and ranges in microseconds. Compilation and warmup are excluded.
These are isolated operators. The two arms in each row share the same inputs.
Each row retains its own timestamp. The profile timestamp marks the last included run.

| B | Hq / Hkv | D | L | Splits | Baseline µs | Candidate µs | Median change | Wins | Recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16 / 8 | 128 | 8192 | 16 | 365.60 (328.42–405.08) | 348.22 (344.12–376.30) | -4.75% | 28/40 | inconclusive |
| 1 | 16 / 8 | 128 | 8192 | 2 | 358.70 (329.47–391.21) | 206.73 (199.34–238.97) | -42.37% | 40/40 | candidate |
| 1 | 16 / 8 | 128 | 8192 | 4 | 361.80 (328.98–406.12) | 329.61 (316.73–351.96) | -8.90% | 38/40 | candidate |
| 1 | 48 / 8 | 128 | 16384 | 4 | 2482.49 (2277.66–2752.61) | 989.17 (938.07–1300.29) | -60.15% | 40/40 | candidate |
| 1 | 48 / 8 | 128 | 2048 | 4 | 138.54 (131.15–171.93) | 102.64 (100.18–108.02) | -25.92% | 40/40 | candidate |
| 1 | 48 / 8 | 128 | 8192 | 16 | 948.54 (782.37–1209.19) | 595.12 (586.63–609.04) | -37.26% | 40/40 | candidate |
| 1 | 48 / 8 | 128 | 8192 | 4 | 937.02 (697.67–1100.47) | 489.23 (474.24–556.25) | -47.79% | 40/40 | candidate |
| 1 | 8 / 2 | 256 | 2048 | 4 | 46.42 (43.43–48.01) | 40.21 (38.01–50.34) | -13.38% | 39/40 | candidate |
| 1 | 8 / 2 | 256 | 8192 | 32 | 185.14 (147.96–199.73) | 301.84 (295.49–315.17) | +63.03% | 0/40 | baseline |
| 1 | 8 / 2 | 256 | 8192 | 4 | 175.48 (157.92–199.17) | 116.56 (113.17–147.49) | -33.58% | 40/40 | candidate |
| 1 | 8 / 2 | 256 | 8192 | 8 | 180.79 (154.38–198.86) | 217.19 (196.56–259.29) | +20.13% | 0/40 | baseline |
| 4 | 32 / 4 | 128 | 2048 | 2 | 469.29 (436.00–490.03) | 218.62 (213.57–225.82) | -53.42% | 40/40 | candidate |
| 4 | 32 / 4 | 128 | 2048 | 8 | 467.85 (441.72–483.54) | 268.23 (264.32–280.22) | -42.67% | 40/40 | candidate |
| 4 | 32 / 4 | 128 | 8192 | 4 | 3217.18 (3046.86–3359.00) | 1082.80 (1021.02–1173.94) | -66.34% | 40/40 | candidate |

Reproduce one row from the repository root.

```bash
uv run --locked metalinfer tune --op paged --case 1 48 8 128 8192 4 --lock /tmp/enginetailor-metal.lock
```
