# h3.c shader library

The full Metal shader library from antirez/h3.c and the Objective-C host that
launches it.

- Upstream: https://github.com/antirez/h3.c at `8974cc055ea9c02fcd14cc27dfda3e1027c05153`
- License: MIT, Copyright (c) 2026 Salvatore Sanfilippo. See `LICENSE`.
- Third-party pieces adapted into the shaders: ccv's Metal FlashAttention
  `NAMatMulKernel` and `NAInt8MatMulKernel`, BSD-3-Clause, Copyright (c) 2010
  Liu Liu. See `THIRD_PARTY_NOTICES.md`.
- The EngineTailor MiniMax-H3 lane imported this via `git archive 8974cc05`.
  66 files came unchanged. One deliberate deviation, D1, is recorded below.

## Files

| File | Role |
| --- | --- |
| `h3_shaders.metal` | 4333 lines of MSL: linear, qkv, rope, swiglu, norm, attention, adaln, VAE, DiT |
| `h3_gpu.m` | Objective-C host: `MTLDevice`, `MTLCompileOptions`, `MTLComputePipelineState`, dispatch |
| `h3_gpu.h` | Host header |

This is a pure Metal library. It has no MLX dependency and no Python. The
host owns the device and the pipelines. The library can be extracted as is.

## Deviations

**D1.** In `h3_gqa_causal_bf16`, the EngineTailor lane added a missing
threadgroup barrier between the maximum reduction and the local sum:

```diff
     float maximum = reductions[0];
+    threadgroup_barrier(mem_flags::mem_threadgroup);
     float local_sum = 0.0f;
```

Owner decision 2026-11-24: the lane baseline is upstream plus D1. This file
keeps the deviated source. The barrier is required for correctness. The
upstream file is the reference for what changed.

## How this sits in the repo

The shaders are self-contained. The host in `h3_gpu.m` is the launch contract.
A `metal-kernels` spec can drive these kernels, but the host is the authority
on geometry and buffer layout for each of the roughly 100 entry points. Do not
re-derive geometry from the shader bodies when the host already states it.
