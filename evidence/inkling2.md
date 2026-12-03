# inkling2 kernels

Three custom kernels in the EngineTailor inkling2 native engine. They ran
inside the engine that carried the oMLX 0.8.2 lane. This file records where
each kernel came from and what accepted it.

## Kernels

**attn_res** (`omlx_inkling2_attn_res_{blocks}_{queries}`). Fused depth
mixing. One threadgroup per token row. It dots every source with every query,
softmaxes over sources, and takes the weighted sum without stacking the
sources. The source is generated per `(blocks, queries)` as a Python
f-string. The generator is `enginetailor/models/inkling2/vendor/kernels.py:19`.
The generated body is not stored as a static file. It is a function of
`blocks` and `queries` at runtime.

**flash_banded** (`omlx_inkling2_flash_banded`). BF16 prefill flash
attention. 32 query by 16 key tiles, four simdgroups, log2 online softmax,
simdgroup 8x8 MMA. Handles a relative bias band, per-query sinks, a sliding
window, and left padding. Source extracted to `kernels/gpu/flash_source.metal`
from `kernels.py:148`. Launch site `kernels.py:335`.

**route_topk** (`omlx_inkling2_route_topk`). Fused sigmoid, top-k by
score plus bias, and renormalized unbiased weights. SIMD prefix-min
selection. Source extracted to `kernels/gpu/router_source.metal` from
`kernels.py:467`. Launch site `kernels.py:512`. Gated on GPU and `E`
multiple of 32. CPU and odd `E` take the Python fallback.

## Acceptance

The gate is a quality gate, not a throughput comparison. The engine's
registered gate is teacher-forced top-1 agreement against a frozen oracle
over 384 positions.

| run | result |
| --- | --- |
| GATE (teacher-forced) | PASS 99.740% (383/384); one miss, p4096 pos 77, rank 1, gap 0.048 |
| negative control | CONTROL PASS, corrupted 49.740% (191/384) |
| semantic review | 7/7, both controls convicted |

Measured on the unmodified baseline, oMLX original arm, MTP on, M5 Ultra
96 GB. Source: `enginetailor-inkling2-native/docs/CALIBRATION.md:61-70` and
`campaigns/inkling2-mini-m5ultra-bringup/OBJECTIVE.md:67-68`.

## What this evidence is not

No throughput measurement against MLX exists for these three kernels. The
gate proves the kernels are faithful to the model. It does not prove they are
faster than anything. Do not cite this file as a speedup.

The gate is also the unmodified baseline's gate. It measures the quality of
the lane these kernels belong to, not the kernels in isolation.
