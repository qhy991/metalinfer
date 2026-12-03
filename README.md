# metal-kernels

Apple Silicon inference kernels for GPU and the Apple Neural Engine (ANE).
Each kernel ships with its correctness gate and its measured comparison
against the stack it replaced.

The kernels come from three engines: apxinf, the EngineTailor inkling2 native
engine, and the EngineTailor MiniMax-H3 native engine. This repo holds the
kernels and their bench receipts. The engines keep the model graphs that call
them.

## What is here

Four sections. The first three are kernel lanes. The fourth is evidence.

**GPU Metal kernels.** Metal 4 `MetalPerformancePrimitives` GEMM and epilogue
fusions, plus elementwise and recurrence fusions. The strongest inherited win
over an MLX composed baseline is the d3-lite native `fused_prep` arm at
2705.2 ms against the MLX stock 3278.4 ms, a 17.5% reduction on M4
(`evidence/apxinf.md`, source `ET-TO-APXINF-MIGRATION.md:425-439` in
apxinf). That number was measured in apxinf, not in this repo. This repo's
own first paired receipt is `evidence/receipts/packed_residual_rmsnorm.md`,
a same engine, different launch structure comparison at -21.5% mean on
`applegpu_g17d`.

**ANE kernels.** The GPU to ANE tile exchange: `ane_tile_handoff.metal` and
`ane_tile_merge.metal`. The measured win over the closed ANEForge compiler is
the Clef ANE MLP tile at 9.30 ms against 10.57 ms at the production INT8
shape (`evidence/ane.md`, source `ANEFORGE-EVAL.md:54-66` in apxinf). That
is a system result. The apxinf arm wins through Core ML graph partitioning
and the tile exchange, not through a Metal shader. The ANE programs
themselves are ML Program packages written by the apxinf `apxinf-coreml`
crate. They are not Metal shaders. They stay with the engine that builds
them.

**inkling2 and MiniMax-H3 kernels.** The model specific kernels of both
EngineTailor native engines. inkling2 contributes flash banded attention, a
top-k MoE router, and an attention-residual depth mixing kernel. MiniMax-H3
contributes the qwen3_tts stock-boundary norm and RoPE kernel and the vendored
h3.c shader library, 4333 lines of MSL with an Objective-C host and no MLX.
Their acceptance evidence is the teacher-forced gate and the E2E judge. See
`evidence/inkling2.md` and `evidence/minimax-h3.md`.

## Design

The kernels are MSL source files. They do not build at this repo's build time.
A host library compiles them at run time into `MTLLibrary` objects. The host
library owns the device, the command queue, and the buffer bindings.

A kernel declares its contract in a small spec record: name, source, argument
layout, output shapes, and the grid and threadgroup it needs. One launcher
turns that spec into a launch. A bench binary takes a spec and a shape and
reports the paired timings.

This shape keeps two things apart. The `metal_kernel` launcher is engine
independent, so an engine can call a kernel without owning the whole runtime.
The bench harness is also engine independent, so a kernel's numbers are not
tied to one engine's model.

## Layout

```
crates/metal-kernels/       host library: device, launcher, specs
crates/metal-kernels-bench/  bench binary and correctness gates
kernels/gpu/                 MSL shaders for the GPU
kernels/ane/                 MSL shaders for the GPU to ANE handoff
kernels/include/             headers shared by shaders
kernels/vendor/h3c/          vendored h3.c shader library and Metal host
evidence/                    per engine measurement inventory
evidence/receipts/           raw paired samples and local bench receipts
tools/                       extraction scripts
```

## Claims

Every performance claim in this repo names the device, the shape, and the
baseline. A claim without a paired sample is not a claim. Cross run speedup
arithmetic is out. See `doc/measure.md` for the contract.

Do not compare these kernels against Accelerate, the AMX, or llama.cpp unless
the comparison is same condition. No measurement of that kind exists in this
repo today.

## License

Apache-2.0 with MIT derived sections. `NOTICE` lists every upstream and the
revisions they come from. Carry `NOTICE` with any copy.
