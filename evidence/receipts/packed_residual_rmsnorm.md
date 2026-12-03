# packed_residual_rmsnorm paired receipt

Fused residual add plus RMSNorm in one launch, against the two launch
baseline: `add_bf16` then `rmsnorm_bf16`.

- Device: `applegpu_g17d`, Apple Silicon, macOS with Metal 4 available
- Shape: one BF16 row of width 2048, 256 threads, epsilon 1e-5
- Boundary: GPU kernel time from `MTLCommandBuffer.GPUStartTime` to
  `GPUEndTime`, after commit and wait. No allocation or compilation inside
  the timed region.
- Blocks: 40, alternating AB and BA order
- Parity: 2048 of 2048 normalized columns bit exact between arms

Raw samples: `evidence/receipts/packed_residual_rmsnorm.json`.

## Result

| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |
| --- | --- | --- | --- | --- | --- |
| candidate, one launch | 9.00 | 8.42 | 2.88 | 7.00 | 18.87 |
| baseline, two launches | 11.47 | 11.33 | 2.00 | 9.58 | 17.96 |

Candidate wins 38 of 40 paired blocks. Mean delta is -21.5%. Median delta is
-25.6%. Paired t is 5.05 on 39 degrees of freedom. The sign test gives a
two-tailed p below 0.0001.

## What the spread means

Two candidate samples, blocks 13 and 19, are roughly 9 us above their paired
baseline. Both are about 19 us, which is close to the baseline's own worst
sample of 18 us at block 22. The outliers are not on the same blocks, so
they do not look like one shared interference event. They look like
per-block noise from the GPU clock and scheduling.

AB blocks show candidate 8.2 us and baseline 12.1 us. BA blocks show
candidate 9.8 us and baseline 10.8 us. The gap is smaller when the candidate
runs second in the block. This is a real order effect. The receipt keeps
both orders, so the reported mean covers both. Do not quote the AB-only
gap.

A split half of the candidate samples alone differs by 7.9%. That is the
A/A noise floor of this run. The measured 21.5% mean delta is about 2.7
times that floor. The per-pair result, 38 of 40, is the stronger evidence
because it does not depend on the mean.

## Not in this receipt

Metal locks. `vm_stat` swap accounting. Thermal throttling state. Source
revision. The apxinf benches that these kernels came from held these gates.
This run did not. Add them before promoting this number past a local
reproduction.

This receipt is a same engine, different launch structure comparison. It is
not a comparison against MLX. It reproduces the shape of the apxinf result
at `QWEN3-DECODE.md:328-329`, which measured -4.8 to -5.0% inside a compiled
decode step. The boundary and the baseline differ. Do not merge the two
numbers.
