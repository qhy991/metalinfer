"""Minimal MetalInfer PyTorch MPS quickstart — true in-place PagedAttention + fused kernels.

Run on Apple Silicon with PyTorch MPS installed:
    uv run python examples/python_torch_mps_quickstart.py
"""

from __future__ import annotations

import torch

import metalinfer.device as mi_dev
import metalinfer.torch as mit


def main() -> None:
    assert torch.backends.mps.is_available(), "PyTorch MPS is required"
    print(f"Device: {mi_dev.device_name()} ({mi_dev.architecture()}), PyTorch {torch.__version__}")

    # 1. True zero-copy in-place PagedAttention KV-cache update
    num_blocks, block_size, hkv, d = 16, 16, 4, 128
    k_cache = torch.zeros((num_blocks, block_size, hkv, d), dtype=torch.bfloat16, device="mps")
    v_cache = torch.zeros((num_blocks, block_size, hkv, d), dtype=torch.bfloat16, device="mps")
    ptr_k, ptr_v = k_cache.data_ptr(), v_cache.data_ptr()

    key = torch.randn((4, hkv, d), dtype=torch.bfloat16, device="mps")
    val = torch.randn((4, hkv, d), dtype=torch.bfloat16, device="mps")
    slot_mapping = torch.tensor([0, 1, 16, 17], dtype=torch.int32, device="mps")
    mit.paged_kv_write(key, val, k_cache, v_cache, slot_mapping)
    assert k_cache.data_ptr() == ptr_k and v_cache.data_ptr() == ptr_v
    print("paged_kv_write: OK (true zero-copy in-place, data_ptr unchanged)")

    # 2. Direct block-table online-softmax GQA PagedAttention decode
    q = torch.randn((2, 16, d), dtype=torch.bfloat16, device="mps") * 0.2
    block_table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="mps")
    context_lens = torch.tensor([2, 2], dtype=torch.int32, device="mps")
    attn_out = mit.paged_attention_decode(q, k_cache, v_cache, block_table, context_lens)
    print(f"paged_attention_decode: OK -> out {tuple(attn_out.shape)} {attn_out.dtype}")

    # 3. Single-pass BF16 -> INT8 per-row symmetric quantization
    x = torch.randn((64, 3072), dtype=torch.bfloat16, device="mps")
    x_q, scales = mit.h3_quantize_bf16_int8_rows(x)
    torch.mps.synchronize()
    print(f"h3_quantize_bf16_int8_rows: OK -> q {tuple(x_q.shape)} {x_q.dtype}, scales {tuple(scales.shape)}")


if __name__ == "__main__":
    main()
