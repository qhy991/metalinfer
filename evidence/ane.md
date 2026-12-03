# ANE lane kernels

The ANE lane is not a shader library. It is a Core ML ML Program writer, a
runtime, and two Metal shaders that carry tiles across the GPU to ANE
boundary.

## What the lane is made of

The ML Program writer lives in the apxinf `apxinf-coreml` crate. It builds FP16
ML Program packages in Rust. No Python, no coremltools. Supported operations:
`constexpr_blockwise_shift_scale`, `conv`, `mul`, `add`, `real_div`,
`maximum`, `tanh`, `abs`, `identity`, `reduce_max`, `split`. The runtime
compiles a package to `.mlmodelc`, caches it by digest, and loads it with
`ComputeUnits::CpuAndNeuralEngine`.

That crate stays with the engine. It is not a Metal kernel and does not come
here. The two shaders that do come here carry the tile exchange.

## The boundary kernels

| File | Role |
| --- | --- |
| `kernels/ane/ane_tile_handoff.metal` | One pass: the GPU share's FP16 rows padded to `ROWS`, plus every ANE tile channels first, zero past the `N` real tokens, written to the packed layout |
| `kernels/ane/ane_tile_merge.metal` | Merge ANE tile shards back into the row layout |

Both are pure MSL. They compile through the `metal-kernels` launcher. The
handoff kernel is generated per `(C, TILE, ROWS)` config in the source engine.

## Measured results

| Claim | Device | Baseline | Result | Source |
| --- | --- | --- | --- | --- |
| Clef ANE MLP tile, production INT8 shape | M1 Pro class | ANEForge, closed ANE compiler, 10.57 ms | 9.30 ms, ANEForge 13.7% slower | `apxinf-metal/metal-d1-port-3791b771bf74/docs/mario-opt/ANEFORGE-EVAL.md:54-66` |
| Clef ANE MLP tile, FP16 | M1 Pro class | ANEForge 19.58 ms | 14.17 ms, +38.2% | same file, lines 54-66 |
| Clef Qwen3-0.6B, model level | M1 Pro class | ANEForge 17.9 tok/s | 95.9 tok/s, 5.4x; ANEForge output numerically collapsed | `ANEFORGE-EVAL.md:114-117,126,176` |
| Clef 32-layer request, GPU plus ANE vs GPU only | M1 Pro class | GPU only 3603 ms | 2790 ms, 1.29x | `apxinf-metal/clean-x/doc/coreml-ane.md:31-32` |
| M4 neuron-split ANE share | M4 | default auto 441.3 ms | 382.2 ms, -13.4%, max delta p 0.00025 | `apxinf-metal/docs-m4-final/docs/mario-opt/M4-VS-M1PRO.md:81` |
| Qwen-Image 512 square, GPU plus ANE | M4 | GPU only 141.6 s | 97.8 s, -30.9% | `apxinf-metal/clean-x/crates/apxinf-model/src/metal_qwen_image/README.md:113-115` |

## How to read these numbers

The ANEForge rows compare two closed-stack compilers at the same shape. They
are the only closed-source comparison in this repo. The apxinf arm wins
through Core ML graph partitioning and the tile exchange, not through a
Metal shader. The two shaders here are the plumbing. They are required for
the result but they are not what makes it fast.

The GPU plus ANE rows compare the apxinf lane against the apxinf GPU-only
lane. Same engine, different placement. These are system results.

ANEForge wins at small fixed-overhead shapes: 1.13 ms against 0.43 ms. The
apxinf writer has higher fixed cost. The win is at production shapes.

## What is not here

ANE program packages, the Core ML writer, the placement and admission logic,
and the per-family ANE admission predicates. They are engine code. They
depend on model graphs and checkpoint layouts. They do not extract as
kernels.
