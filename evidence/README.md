# Evidence

One file per source engine. Each file names the kernels, the device, the
baseline, and the measured result with a source path inside the original
repo.

| File | Engine | What it supports |
| --- | --- | --- |
| `apxinf.md` | apxinf | GPU lane wins over MLX composed baselines and the ANEForge closed stack |
| `ane.md` | apxinf, EngineTailor | ANE lane: tile exchange kernels, Core ML placement results, ANEForge comparisons |
| `inkling2.md` | apxinf, EngineTailor | Inkling-2 decode, MoE `slot_m4`, verify attention, and Gumbel-Max sampling gates & receipts |
| `minimax-h3.md` | EngineTailor (`h3-metal`) | MiniMax-H3 DiT fusion gates & paired vs-MLX receipts (`h3_qkv_rope_bf16`, `h3_gate_adaln_bf16`) + shader inventory |
| `pytorch-mps.md` | MetalInfer (`metalinfer.torch`) | PyTorch MPS backend (`torch.mps.compile_shader`), true in-place `paged_kv_write`, `paged_attention_decode`, and 7 paired AB/BA vs-PyTorch-MPS receipts |
| `qwen4.md` | EngineTailor (`qwen4`), apxinf | Qwen4-35B-A3B-FP8 decode kernels: provenance, exactness contracts, and what the 23 Rust gates measure. No paired receipt |

## Power receipts

Power is a second axis. `tools/power_bench.py` writes `<kernel>-power.json`
here with the schema tag `metalinfer-power.v1`. A receipt is whole-machine
energy above an idle baseline, per kernel call, from a run that held both
locks with no foreign benchmark process. Only a receipt with `"valid": true`
counts. The contract is in `doc/measure.md` "Power receipts".

## Rule

A row in these files is a claim. The claim is only valid when the device,
shape, baseline, and source path are all present. A row without one of those
four is a note, not a claim.

A claim that compares GPU plus ANE against GPU is a system result. It does
not belong in a kernel's row. `apxinf.md` marks those separately.

A claim with no raw paired sample behind it is not a claim. `doc/measure.md`
is the contract.
