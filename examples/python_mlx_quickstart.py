#!/usr/bin/env python3
"""Minimal MetalInfer Python/MLX drop-in quickstart.

Run from repo root:
    uv run python examples/python_mlx_quickstart.py
"""
from __future__ import annotations

import mlx.core as mx
import metalinfer as mi


def main() -> None:
    print(f"Device: {mi.device_name()} ({mi.architecture()}), MLX {mx.__version__}")

    # 1. Dynamic per-row BF16 -> INT8 quantization (9.23x vs stock MLX on M5 Ultra)
    x = (mx.random.normal((64, 3072)) * 1.5).astype(mx.bfloat16)
    q, scales = mi.h3_quantize_bf16_int8_rows(x)
    mx.eval(q, scales)
    print(f"h3_quantize_bf16_int8_rows: q={q.shape} ({q.dtype}), scales={scales.shape}")

    # 2. Cooperative BF16 QKV split + Q/K RMSNorm + split-half RoPE (8.70x vs stock MLX)
    seq, heads, d, rh = 64, 24, 128, 64
    qkv = (mx.random.normal((seq, 3 * heads * d)) * 0.25).astype(mx.bfloat16)
    qw = mx.ones((d,), dtype=mx.bfloat16)
    kw = mx.ones((d,), dtype=mx.bfloat16)
    ang = mx.zeros((seq, rh), dtype=mx.float32)
    qo, ko, vo = mi.h3_qkv_rope_bf16(qkv, qw, kw, mx.cos(ang).astype(mx.bfloat16), mx.sin(ang).astype(mx.bfloat16), num_heads=heads)
    mx.eval(qo, ko, vo)
    print(f"h3_qkv_rope_bf16: Q={qo.shape}, K={ko.shape}, V={vo.shape}")

    # 3. Fused Gated-DeltaNet operand prep (6.04x vs stock MLX)
    t, hk, hv, dk, dv, s = 64, 8, 8, 128, 128, 4
    c = 2 * hk * dk + hv * dv
    gdn_x = (mx.random.normal((1, t, c)) * 0.25).astype(mx.bfloat16)
    gdn_w = (mx.random.normal((c, s)) * 0.25).astype(mx.bfloat16)
    gq, gk, gv = mi.gdn_fused_prep(gdn_x, gdn_w, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv)
    mx.eval(gq, gk, gv)
    print(f"gdn_fused_prep: q={gq.shape}, k={gk.shape}, v={gv.shape}")

    # 4. Deterministic GPU SplitMix64 Gumbel-Max sampling (2.78x vs stock MLX)
    logits = mx.random.normal((4, 32768)).astype(mx.float32)
    toks = mi.sample_gumbel(logits, seed=42, base_pos=0, temperature=0.7)
    mx.eval(toks)
    print(f"sample_gumbel: tokens={toks.tolist()}")


if __name__ == "__main__":
    main()
