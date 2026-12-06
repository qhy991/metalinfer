# PyTorch MPS Backend & In-Place PagedAttention Evidence

`metalinfer.torch` executes the exact same body-only Metal shaders in
`kernels/gpu/*.metal` through PyTorch's native `torch.mps.compile_shader(...)`
API — zero duplicated MSL across Rust Native, MLX, and PyTorch MPS.

## Why PyTorch MPS Matters Alongside MLX

`mx.fast.metal_kernel` executes inside MLX's pure-functional lazy DAG: every
kernel returns freshly allocated output arrays and cannot mutate an existing
buffer in place. That works well for stateless fusions and read-only attention
(`paged_attention_decode`), but **true zero-copy in-place KV-cache scatter**
(`paged_kv_write`) requires mutable `device T*` buffers.

Both **Rust Native Metal** (`crates/metalinfer`) and **PyTorch MPS**
(`metalinfer.torch`) bind mutable buffers directly (`data_ptr()` unchanged,
zero copy, zero allocation):

| Capability | Rust Native Metal | PyTorch MPS (`metalinfer.torch`) | MLX (`metalinfer`) |
| --- | :---: | :---: | :---: |
| Single-source `kernels/gpu/*.metal` | Yes | Yes | Yes |
| `paged_attention_decode` (direct block-table online-softmax GQA) | Yes | Yes (`2.32×` vs stock MPS) | Yes (`1.72×` vs stock MLX) |
| `paged_kv_write` (true zero-copy in-place `inout` KV scatter) | Yes | Yes (`3.10×` vs stock MPS) | N/A (functional DAG) |
| Cached MPS scalar buffers (avoids ~197 µs CPU→MPS H2D sync) | N/A | Yes (`scalar_f32` / `scalar_i32`) | Native |

## Paired AB/BA Receipts vs. Stock PyTorch MPS (`2.15.0`)

Hardware: `Apple M5 Ultra` (`applegpu_g17d`), macOS 27.2.1. Every run verified
numerical parity before timing, held both exclusive GPU locks with zero foreign
GPU processes, and ran 40 alternating AB/BA blocks (`metalinfer.bench_torch`).

| Kernel | Shape | MetalInfer | Stock PyTorch MPS | Median Delta | Speedup | Wins | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `h3_gate_adaln_quantize_int8` | `R=1024, W=3072, SLOTS=6, BF16→INT8` | `36.16 µs` | `738.86 µs` | `-95.11%` | **20.43×** | `40/40` | `receipts/h3_gate_adaln_quantize_int8_vs_torch_mps.md` |
| `h3_qkv_rope_bf16` | `SEQ=1024, H=24, D=128, BF16` | `57.95 µs` | `566.50 µs` | `-89.77%` | **9.78×** | `40/40` | `receipts/h3_qkv_rope_bf16_vs_torch_mps.md` |
| `gdn_fused_prep` | `T=512, Hk=Hv=16, Dk=Dv=128, S=4, BF16` | `34.66 µs` | `248.84 µs` | `-86.07%` | **7.18×** | `40/40` | `receipts/gdn_fused_prep_vs_torch_mps.md` |
| `h3_quantize_bf16_int8_rows` | `R=1024, W=3072, BF16→INT8` | `22.00 µs` | `149.04 µs` | `-85.24%` | **6.78×** | `40/40` | `receipts/h3_quantize_bf16_int8_rows_vs_torch_mps.md` |
| `attn_res` | `R=256, NS=3, Q=2, H=2048, F32` | `18.96 µs` | `100.35 µs` | `-81.10%` | **5.29×** | `40/40` | `receipts/attn_res_vs_torch_mps.md` |
| `paged_kv_write` (in-place) | `T=64, pool=512×16, Hkv=8, D=128, BF16` | `9.95 µs` | `30.88 µs` | `-67.77%` | **3.10×** | `40/40` | `receipts/paged_kv_write_vs_torch_mps.md` |
| `paged_attention_decode` | `B=4, Hq=32, Hkv=4, D=128, blk=16, ctx=2048, BF16` | `113.36 µs` | `262.93 µs` | `-56.89%` | **2.32×** | `40/40` | `receipts/paged_attention_decode_vs_torch_mps.md` |

## Paired AB/BA Receipt vs. Stock MLX (`0.32.5`)

| Kernel | Shape | MetalInfer | Stock MLX (`gather + mx.fast.sdpa`) | Median Delta | Speedup | Wins | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `paged_attention_decode` | `B=4, Hq=32, Hkv=4, D=128, blk=16, ctx=2048, BF16` | `62.03 µs` | `106.70 µs` | `-41.87%` | **1.72×** | `40/40` | `receipts/paged_attention_decode_vs_mlx.md` |

## Rust Native Correctness Gates

- `metalinfer-bench gate paged_kv_write` — `4 tokens -> 8×16×4×128`, in-place bit-exact (`0.0` diff)
- `metalinfer-bench gate paged_attention_decode` — `B=2, Hq=8, Hkv=2, D=128`, `max_abs = 0.000976`
