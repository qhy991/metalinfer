# multirow_gemv_qkv3 paired receipt

3-way routed sliding-attention `in_proj` GEMV (`1x multirow_gemv_qkv3`) against
three separate `multirow_gemv_bf16` launches (`Q`, `K`, `V` projections).

- Device: `applegpu_g17d`, Apple Silicon (M5 Ultra)
- Shape: `R=4, IN=2048, OUT=6144` (splits `4096 / 5120 / 6144`), BF16
- Boundary: GPU kernel time from `MTLCommandBuffer.GPUStartTime` to
  `GPUEndTime`, after commit and wait. No allocation or compilation inside
  the timed region.
- Blocks: 40, alternating AB and BA order
- Parity: `4 x 6144` (24,576 elements) bit exact between arms

Raw samples: `evidence/receipts/multirow_gemv_qkv3.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | --- | --- | --- | --- | --- |
| candidate, 1 fused routed launch | 42.83 | 33.29 | 24.19 | 32.25 | 169.58 |
| baseline, 3 separate GEMV launches | 69.18 | 61.52 | 21.62 | 60.37 | 170.46 |

Candidate wins 38 of 40 paired blocks. Mean delta is `-38.09%`. Median delta is
`-45.89%`. Paired `t` is `6.20` on 39 degrees of freedom.

## What the spread means

Both arms show tight steady-state floors (`min 32.25 us` / `median 33.29 us` for
the candidate vs `min 60.37 us` / `median 61.52 us` for the baseline) plus a few
short clock-ramp / OS-scheduling spikes up to ~170 us that inflate stdev and the
split-half A/A floor (`19.43%`).

Order effect is negligible: AB blocks average `42.83 us` vs `70.41 us`; BA blocks
average `42.82 us` vs `67.95 us`. The per-pair win count (`38/40`) and median
separation (`-45.89%`) confirm the launch-consolidation win is real on
`applegpu_g17d`.

## Not in this receipt

Metal locks, `vm_stat` swap accounting, and thermal throttling state were not
recorded during this local reproduction.

This receipt is a same-engine, different launch-structure comparison
(`1x multirow_gemv_qkv3` vs `3x multirow_gemv_bf16`). It is not yet a paired
comparison against MLX stock `matmul`.
