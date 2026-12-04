# Measurement contract

A kernel's performance claim in this repo follows four rules.

1. Report raw paired samples. Each arm runs inside one process, one after
   another, under the same locks. The bench writes every sample. Do not
   report only a mean or a median.
2. Bind the claim to its environment. Record the Metal architecture string,
   the macOS version, the chip, and the source revision. A claim from another
   device or revision is a different claim.
3. Do not do speedup arithmetic across runs. Two numbers measured on different
   occasions are not a pair. Only the paired samples in one receipt are a
   pair.
4. Name the timing boundary. State what starts and stops the clock, and
   whether allocation, compilation, or host synchronization sits inside it.

A paired receipt has this shape. The bench binary writes it.

```
device: applegpu_g16g
os: 26.1
chip: M4
revision: 3a33231
boundary: one kernel launch, GPU to completion, no allocation
samples_ms: { stock: [...], candidate: [...] }
```

## Correctness before timing

A kernel passes its correctness gate first. The gate compares outputs against
an independent reference at every shape the kernel advertises. The reference
is a host implementation or another engine's op. A kernel whose gate fails
has no timing result in this repo.

## Qualification per architecture

Apple GPUs differ by generation. A geometry or tiling that wins on one
architecture can lose on another. A kernel gates its enablement on the
architecture string. Each accepted value comes from a paired receipt on a
device of that architecture.

A kernel that changes reduction order or rounding also needs the numerical
qualification on that architecture. A kernel that only changes geometry
keeps the paired timing gate. Output tiling, threadgroup shape, and
independent column splits fall in this second class.

## What does not count

A model level result where the candidate and the baseline differ in more than
the kernel. The Clef GPU plus ANE 1.56 times against mlx-clef is this kind of
result. The apxinf pure GPU reference in that same table is 0.959 times. It is
a system result, not a kernel result.

A comparison against a baseline that is not the current stock. The reference
arm is whatever the target engine ships on the measured day.

A measurement with the wrong boundary. Construction, compilation, and warming
are reported separately from warm inference.

## Power receipts

Power is a second axis, measured apart from timing. `tools/power_bench.py`
takes a receipt for one kernel with the load from `metalinfer-bench power-loop`.
It samples the machine rails with `tools/power.py`, subtracts an idle window,
and divides by the number of kernel calls in the load window.

A power receipt is a whole-machine reading. The number includes the CPU, the
GPU, and the ANE rail together, so it counts only while nothing else uses them.

- Hold both measurement locks (`/tmp/enginetailor-metal.lock` and
  `~/.cache/enginetailor/metal-measure.lock`) for the whole run. A run that
  could not take both locks is not a receipt.
- Refuse the run when a foreign benchmark process is present. The tool checks
  before it starts and leaves any process it finds alone.
- Require at least 98 % sample coverage on every window. A stalled sampler
  leaves gaps, and the gap is not energy.
- Require the idle GPU rail below 2 W. Above that, the baseline is not idle.
- Subtract the idle baseline, then report the energy above it per call. Do not
  read precision into the digits.
- Compare power numbers only within one run and one machine. The A/A spread on
  this hardware is about 7 % at the joules-per-request level, so a smaller
  difference between two arms is not a difference.
- Read per-call energy against the loop's call time. A kernel that runs far
  below a millisecond leaves most of the load window in host launch, not GPU
  work, so the CPU rail carries the number. Prefer kernels with real GPU time
  per call, or compare one kernel against an alternative implementation of it
  inside the same run.
- Report energy-delay product as energy per call times latency per call, both
  from the same window.

The receipt carries the schema tag `metalinfer-power.v1` and a `valid` flag. A
receipt with `"valid": false` stays out of `evidence/receipts/`.
