# apxinf GPU lane kernels

The GPU lane kernels in this repo came from apxinf. This file is the
measurement inventory. Every row names the device, the shape or workload,
and the baseline. Source paths are inside the apxinf repo.

## Wins over MLX composed baselines

| Claim | Device | Baseline | Result | Source |
| --- | --- | --- | --- | --- |
| d3-lite native `fused_prep` fastest of four arms | M4 | MLX stock 3278.4 ms, ET promoted 2901.1 ms | 2705.2 ms, 17.5% faster than MLX stock, 6.8% faster than ET | `clean-x/docs/mario-opt/ET-TO-APXINF-MIGRATION.md:425-439` |
| Qwen3-0.6B decode, mixed W8 | M4 | bf16 compiled 13.561 ms TPOT | 7.582 ms, -44.1% in all three suites | `metal-d1-port-3791b771bf74/docs/mario-opt/QWEN3-DECODE.md:111-115` |
| Qwen3-0.6B decode, mixed W8 | M1 Pro | bf16 compiled 9.809 ms TPOT | 6.702 ms, -31.7% | `metal-d1-port-3791b771bf74/docs/mario-opt/QWEN3-DECODE.md:25-26` |
| d3-lite bundled GDN + conv + rope | M1 Pro | ET stock | +4.27%, CI [+4.1555, +4.8408], 24/24 pairs faster | `clean-x/docs/mario-opt/ET-TO-APXINF-MIGRATION.md:106-108` |
| d3-lite `gdn_block=fused_prep` | M4 | ET stock | +3.55%, CI [+3.05, +4.01], 16/16 pairs faster | `clean-x/docs/mario-opt/ET-TO-APXINF-MIGRATION.md:228-241` |
| d3-lite causal depthwise conv alone | M1 Pro | ET stock | +0.5126%, CI [+0.18, +0.85] | `clean-x/docs/mario-opt/ET-TO-APXINF-MIGRATION.md:106-108` |
| Fused residual add + RMSNorm | M4 | deferred residual + fused norm | -4.8 to -5.0%, 192/192 tokens identical | `metal-d1-port-3791b771bf74/docs/mario-opt/QWEN3-DECODE.md:328-329` |
| Qwen3-TTS SwiGLU GEMV fusion | M4 | stock | +1.66%, p=0.013, 8 utterances, gated to `applegpu_g16g` | `clean-x/crates/apxinf-model/src/metal_qwen3_tts/README.md:75-81` |
| Qwen-Image MPP GEMM | M4 | quantized matmul, measured faster | 1.09x at bit-exact parity | `clean-x/crates/apxinf-model/src/metal_qwen_image/README.md:64-74` |

## Wins over closed or third-party stacks

| Claim | Device | Baseline | Result | Source |
| --- | --- | --- | --- | --- |
| Clef ANE MLP tile, production INT8 shape | M1 Pro class | ANEForge, closed ANE compiler, 10.57 ms | 9.30 ms, ANEForge 13.7% slower | `metal-d1-port-3791b771bf74/docs/mario-opt/ANEFORGE-EVAL.md:54-66` |
| Qwen3-0.6B model level | M1 Pro class | ANEForge 17.9 tok/s | 95.9 tok/s, 5.4x, ANEForge output numerically collapsed | `metal-d1-port-3791b771bf74/docs/mario-opt/ANEFORGE-EVAL.md:114-117` |

The ANEForge comparison is a system result. The apxinf arm wins through Core
ML graph partitioning and the GPU to ANE tile exchange, not through a Metal
shader. The Metal shaders that carry the exchange are `ane_tile_handoff.metal`
and `ane_tile_merge.metal` in `kernels/ane/`.

## Negative results kept in the record

These matter for what the repo may claim.

- `gemm_dtype=f16` is -3.68%, NOT-WORTH on M4. MLX F16 GEMM is not faster
  than BF16 there. (`ET-TO-APXINF-MIGRATION.md:167,180,183`)
- The six-knob d3-lite package is only +0.71%. (`ET-TO-APXINF-MIGRATION.md:291`)
- Q/K/V fusion and SiLU-epilogue fusion were NOT-WORTH.
  (`QWEN3-DECODE.md:371-375`)
- Matmul-level projection fusion failed parity, 0.049 against a 0.035 limit.
  (`signpost-timeline-candidates-27c7fa7b6590/FUSION-MATMUL.md:214`)
- BM64 qmm retile is measured slower at M=1092 in one fallback tier.
  (`metal_qwen_image/dit.rs:84-92`)

## What does not qualify as a kernel win

The Clef 42-case suite shows apxinf auto at 1428.88 ms against mlx-clef at
2226.43 ms, 1.56x. That is GPU plus ANE against GPU. The apxinf pure GPU
reference in the same table is 2134.44 ms, which is 0.959x. That row is a
system result, not a kernel result.
(`signpost-timeline-candidates-27c7fa7b6590/docs/mario-opt/HANDOVER.md:30-32`)

No measurement exists in apxinf against Accelerate, the AMX, or llama.cpp.
The repo's own policy refuses such comparisons as not same condition.
(`clean-x/doc/serving-system-design-20261009.md:406`)

## Measurement discipline behind these rows

Raw paired samples, exact source and environment binding including the Metal
architecture string, no cross-run speedup arithmetic, and the timing
boundary stated. This is the contract in `doc/measure.md`. Kernels that
change reduction order or rounding also need numerical qualification per
architecture.

## Isolated paired AB/BA receipts vs Stock MLX (`applegpu_g17d`, 2026-12-05)

40-block alternating AB/BA runs under exclusive GPU locks (`/tmp/enginetailor-metal.lock`
and `~/.cache/enginetailor/metal-measure.lock`), parity-checked before timing,
MLX `0.32.5` on Apple M5 Ultra (`applegpu_g17d`):

| Kernel | Shape | MetalInfer median | MLX stock median | Median Δ (Speedup) | Paired wins | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `interleaved_qk_norm_rope` | `B=1, L=1024, H=24, D=128, BF16` | `56.07 us` | `454.83 us` | `-87.67%` (`8.11×`) | `40/40` (`t=16.14`) | `evidence/receipts/interleaved_qk_norm_rope_vs_mlx.md` |
| `gdn_fused_prep` | `T=512, Hk=Hv=16, Dk=Dv=128, S=4, BF16` | `32.10 us` | `193.85 us` | `-83.44%` (`6.04×`) | `40/40` (`t=9.56`) | `evidence/receipts/gdn_fused_prep_vs_mlx.md` |
| `causal_depthwise_conv` | `B=1, L=512, C=6144, K=4, BF16` | `26.28 us` | `90.86 us` | `-71.08%` (`3.46×`) | `40/40` (`t=7.03`) | `evidence/receipts/causal_depthwise_conv_vs_mlx.md` |
| `layer_norm_modulate_4096` | `B=1, T=1024, D=4096, BF16` | `19.04 us` | `49.62 us` | `-61.63%` (`2.61×`) | `40/40` (`t=20.48`) | `evidence/receipts/layer_norm_modulate_4096_vs_mlx.md` |
| `gated_residual_layer_norm_modulate_4096` | `B=1, T=1024, D=4096, BF16` | `54.72 us` | `105.78 us` | `-48.26%` (`1.93×`) | `39/40` (`t=24.93`) | `evidence/receipts/gated_residual_layer_norm_modulate_4096_vs_mlx.md` |

### Paired whole-machine power vs Stock MLX (`metalinfer-power-paired.v1`, `Mac17,15`)

- `gdn_fused_prep` (`evidence/receipts/gdn_fused_prep-power-vs-mlx.json`, `"valid": true`, 100% coverage):
  **`-63.2%` GPU energy** (`2.72×`),
  **`-65.3%` whole-machine energy** (`2.88×`),
  **`17.54×` total EDP improvement** vs Stock MLX `0.32.5` in the same run.
