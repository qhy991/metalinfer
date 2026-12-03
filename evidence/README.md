# Evidence

One file per source engine. Each file names the kernels, the device, the
baseline, and the measured result with a source path inside the original
repo.

| File | Engine | What it supports |
| --- | --- | --- |
| `apxinf.md` | apxinf | GPU lane wins over MLX composed baselines and the ANEForge closed stack |
| `ane.md` | apxinf, EngineTailor | ANE lane: tile exchange kernels, Core ML placement results, ANEForge comparisons |
| `inkling2.md` | EngineTailor inkling2 | Teacher-forced gate acceptance for three kernels. No throughput claim |
| `minimax-h3.md` | EngineTailor MiniMax-H3 | Gate acceptance for d3lite and the h3.c lane. No throughput claim |

## Rule

A row in these files is a claim. The claim is only valid when the device,
shape, baseline, and source path are all present. A row without one of those
four is a note, not a claim.

A claim that compares GPU plus ANE against GPU is a system result. It does
not belong in a kernel's row. `apxinf.md` marks those separately.

A claim with no raw paired sample behind it is not a claim. `doc/measure.md`
is the contract.
