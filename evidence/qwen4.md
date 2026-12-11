# Qwen4-35B-A3B-FP8 lane kernels

The Qwen4 lane is 21 GPU kernel bodies for the `Qwen/Qwen4-35B-A3B-FP8`
checkpoint's decode path. This file is the inventory of what was measured for
them. It holds no speed claim: there is no Qwen4 receipt in
`evidence/receipts/`, and no paired timing of any of these bodies exists in
this repo.

## Provenance

`tools/extract_qwen4_engine.py` writes 17 bodies and 5 headers from
EngineTailor's qwen4 engine at revision
`ec3a1d01e330f15fb0f8fffddf95ce8338d2c6df`
(`enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp`). It writes 3
more headers from ApxInf branch `feat/metal-qwen4-native` at revision
`b02fb4215484543f05d07831ab2dde37dd94c45a`, and checks the 4 bodies with no
engine counterpart against that revision. `NOTICE` carries both. The extractor
reads each source with `git show <revision>:<path>`, never from a working
tree, so an uncommitted edit upstream cannot make `--check` fail.

`python3 -I tools/extract_qwen4_engine.py <qwen4_exp_dir> <apxinf_repo> <root> --check`
reports `25 files checked, 0 changed, 4 apxinf bodies verified`.

## Exactness contracts

`ExactnessClass::BitExactMlx` means bit-identical to stock MLX. One Qwen4
kernel declares it.

| Kernel | Class | What was compared | Source |
| --- | --- | --- | --- |
| `mxfp8_gather_gate_up_swiglu` | `BitExactMlx` | The body's output against stock `mx.gather_qmm(mode="mxfp8")` plus the library `swiglu`, `mx.array_equal` on `uint16` patterns, 50 random and 280 hard-magnitude trials, all exact, for all three `(NSG, RPS)` variants | EngineTailor `runs/qwen4-native-mxfp8-gather-swiglu/RESULT.md` §4A, candidate `3963a8c2`, MLX 0.32.4 |
| `mxfp8_down_shared_combine` | `Unspecified` | The body against the engine's tip `41f75e14` op sequence, 330/330 `uint16` `array_equal`. That sequence ends in oMLX's `fused_moe_combine`, a custom kernel, and no record compares that kernel with the stock composition it replaces | EngineTailor `runs/qwen4-native-moe-down-combine/RESULT.md` §4a, candidate `33a5c40e` |
| `hc_mega_*` (8 bodies) | `Unspecified`; three quantized ones `Quantized` | The composed site, norm then down then up, against the stock MLX path, `array_equal` on `written`, `inj` and `mixed`, 50 random and 210 hard-magnitude trials, all exact. The run also probed the pieces it transcribed: the norm reduction on 50 and 280 trials, each GEMV on 20, the BF16 epilogues on 4096 and 2048 values. The record does not say a probe ran one of these bodies alone on its own output | EngineTailor `runs/qwen4-native-hc-megakernel/RESULT.md` §4, candidate `362ac320`, MLX 0.32.4 |
| `qsa_*` (6 bodies) | `Unspecified` | Composed pipelines against stock MLX, `array_equal` on `uint16` patterns: the index score with its mask on 30 trials, each SDPA Pass 1 with Pass 2 and its gate on 120. Each arm ran its own first stage, so no comparison isolates one body | EngineTailor `runs/qwen4-native-tip-reprofile-graph/RESULT.md`, candidate `37b80cc5` |
| `gdn_decode_step`, `gated_delta_pipelined_16`, `moe_router_softmax_topk`, `qsa_indexer_scores` (the four ApxInf bodies) | `Unspecified`; `gated_delta_pipelined_16` is `ReorderedFp32` | Nothing against MLX. The ApxInf sources carry doc sentences, not measurements | ApxInf `b02fb421` |

Every body above is byte-identical at the commit its run measured and at the
revision `NOTICE` names. The comparison for each was made on the upstream
engine, not in this repo, and the raw evidence files those records cite are
not in this repo.

The upstream comparisons ran through MLX's own compile path, and this repo's
Rust launcher does not reproduce its options. MLX v0.32.4 compiles a custom
kernel with `MathMode::Safe` and Metal language 4.1 on macOS 27
(`mlx/backend/common/metal_kernel.h`, `mlx/backend/metal/device.cpp`). The
launcher calls `metal::CompileOptions::new()` and changes nothing, which on
this machine is fast math and language 4.0. A one-off probe built the exact
source the launcher compiles for `mxfp8_gather_gate_up_swiglu`, compiled it
twice with the default language version, once with the launcher's default math
and once with safe math, and dispatched both on the same bytes: 70 trials for
each of the three `(NSG, RPS)` variants, with narrow and with wide weight
distributions. No BF16 element differed in any of the 420 trials. The probe
did not vary the language version, and it is not in the repo, so nothing here
re-checks it.

`gated_delta_pipelined_16` declares `ReorderedFp32` because the body reduces
over `Dk` eight lanes at a time where a reference sums in index order. That
is a statement about the body, measured against a host recurrence in f64.

## `fp_contract_off`

The flag says the MSL enforces `#pragma clang fp contract(off)`. The launcher
does not emit a pragma from it, so it is true only where the body or its
header carries one.

| Builders | Flag | Where the pragma is |
| --- | --- | --- |
| `hc_mega_down_inj`, `hc_mega_down_noinj`, `hc_mega_up_mix` and their three quantized variants | true | `kernels/include/qwen4_hc_mega.h`, around the `hc_exact_*` epilogues the bodies call |
| `hc_mega_norm_write`, `hc_mega_norm_nowrite` | false | None. The header's `contract(off)` region closes before either body, and neither calls an epilogue |
| the three `mxfp8_*` builders | true | `kernels/include/qwen4_mxfp8_moe.h`, around the BF16 epilogues the bodies call. The dequantizers and the dot product keep default contraction |
| `qsa_prep_qk`, `qsa_decode_index_score` | true | In the body, inside the `rope_scale[0] != 1` branch. It reaches to the end of that branch, so the YaRN rotation is uncontracted and the other path is not |
| `qsa_sdpa_pass2_gate` | true | `kernels/include/qwen4_qsa_sdpa_gate.h`, around the one epilogue the body calls |
| the other four `qsa_*` builders | false | None |
| the four ApxInf builders | false | None |

## What the Rust gates measure

23 gates, `metalinfer-bench gate <name>`. Each compares a kernel's output
with a host model of the same arithmetic written from the body. None compares
with MLX, so none of them supports a `BitExactMlx` class.

Device: Apple M5 Ultra, `Mac17,15`, `applegpu_g17d`, macOS 27.2.1, Metal 4.
Run under both measurement locks, `/tmp/enginetailor-metal.lock` and
`~/.cache/enginetailor/metal-measure.lock`.

| Gate | Shape | Result |
| --- | --- | --- |
| `qwen4_hc_mega_norm_write` | `HH=2048`, 4 streams | `won` bit exact over 8192; `normed` 0 of 8192 differ from an ordered RMSNorm |
| `qwen4_hc_mega_norm_nowrite` | `HH=2048`, 4 streams | `normed` 0 of 8192 differ |
| `qwen4_hc_mega_down_inj` | `260 x 8192`, `TM=4` | 24 of 260 differ, worst 0.0078125, 1 BF16 ULP |
| `qwen4_hc_mega_down_noinj` | `256 x 8192`, `TM=4` | 24 of 256 differ, worst 0.0078125, 1 BF16 ULP |
| `qwen4_hc_mega_up_mix` | `8192 x 256`, both `BM`/`TM` | 232 of 4096 differ, worst 0.0078125 |
| `qwen4_hc_mega_down_q_inj` | `260 x 8192`, `TM=4` | 13 of 260 differ, worst 0.0019531, 2 BF16 ULP |
| `qwen4_hc_mega_down_q_noinj` | `256 x 8192`, `TM=4` | 3 of 256 differ, worst 1 BF16 ULP |
| `qwen4_hc_mega_up_q_mix` | `8192 x 256`, both `BM`/`TM` | 284 of 4096 differ, worst 0.0000153, 3 BF16 ULP |
| `moe_router_softmax_topk` | `NE=256`, `K=8` | 8 indices exact, worst 0.00 ULP |
| `mxfp8_gather_gate_up_swiglu` | `K=2048`, `NI=512`, `TOP_K=8`, `NSG=2`, `RPS=1` | worst 2.00 BF16 ULP |
| `mxfp8_down_shared_combine` | `K=512`, `KS=512`, `N=2048`, `TOP_K=8`, `RPS=2` | worst 4.00 BF16 ULP |
| `mxfp8_down_shared_w8_combine` | same, `GS=128` | worst 0.00 ULP |
| `qsa_prep_qk`, `qsa_prep_qk_yarn` | `POS_NDIM` 2 and 3 | 9216 of 9216 bit exact |
| `qsa_decode_index_score` | 512 blocks, `POS_NDIM` 2 and 3 | ranking matches the host; 118 and 123 of 512 keys bit exact |
| `qsa_decode_select_mask` | 1024 blocks, `K=8`, three key banks | 4099 mask bytes bit exact in each bank |
| `qsa_dense_sdpa_gate` | 384 keys over 128 partitions | out worst 0.500 BF16 ULP, partials 0.250 |
| `qsa_masked_sdpa_gate` | 384 keys over 128 partitions | out worst 0.500 BF16 ULP, partials 0.500 |
| `qsa_indexer_scores` | 4 rows, 40 keys, all valid and causal | worst relative 1.191e-7; 0 and 139 of 160 entries `-FLT_MAX` |
| `qwen4_gdn_decode_step` | `HK=16`, `HV=32`, `C=8192` | `conv_out` bit exact, `state_out` worst 2.980e-8 of 0.329, `out` 0.0 of 3.219 |
| `qwen4_gdn_decode_step_shared_keys` | `HK=2`, `HV=8`, `C=1536` | `conv_out` bit exact, `state_out` worst 2.980e-8 of 0.246 |
| `qwen4_gated_delta_pipelined_16` | `HK=16`, `HV=32`, `L=5` | `y` worst 9.660e-4 of 0.469, `next_state` 3.686e-8 of 0.227 |
| `qwen4_gated_delta_pipelined_16_small` | `HK=1`, `HV=2`, `DV=16`, `L=13` | `y` worst 4.812e-4 of 0.291, `next_state` 6.189e-9 of 0.057 |

Two limits of these gates are worth knowing. A wrong KV reduction tree would
pass `qwen4_gdn_decode_step`: the break moves state elements by at most
1.5e-8, inside the slack the host's `exp` leaves against the device's. The
`qsa_decode_index_score` gate checks the ranking and tolerates key bits that
differ from the host's, because a radix sort reads only the order. The
`qsa_decode_select_mask` gate feeds the kernel three banks of 1024 keys: one
with no repeated key, one whose largest key repeats exactly eight times, and
one with three keys above a value that repeats eleven times. Only the third
makes the kernel rank ties, and it selects five of the eleven.

## What this file is not

- Not a receipt. No Qwen4 kernel has a paired AB/BA timing in this repo, so
  the lane has no speed number here.
- Not a qualification on any other architecture. `qualified_architectures` is
  `applegpu_g17d` for every Qwen4 spec because EngineTailor's qwen4 gate ran
  there, which is weaker than the paired receipt `doc/measure.md` asks for.
- Not a Python surface. These kernels have Rust spec builders, compile
  contracts and gates only. `python/metalinfer/ops.py` does not expose them.
