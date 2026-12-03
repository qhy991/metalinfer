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
