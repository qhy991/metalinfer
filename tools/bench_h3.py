#!/usr/bin/env python3
"""Pair operators on local MiniMax-H3 DiT or Qwen3-VL text-encoder slices."""
from __future__ import annotations

import argparse

import mlx.core as mx

import metalinfer as mi
from metalinfer import bench
import checkpoint_bench


def _load(path, layer, names):
    tensors = checkpoint_bench.TensorIndex(path)
    meta = tensors.config
    if (meta.get("_class_name") != "MiniMaxH3DiTModel" or meta["attention_head_dim"] != 128
            or not 0 <= layer < meta["num_layers"]):
        raise ValueError("expected a MiniMaxH3DiTModel transformer directory and valid layer index")
    weights = {name: tensors[name if name == "rope.inv_freq" else f"blocks.{layer}.{name}"]
               for name in names}
    return meta, weights, tensors.digests


def _qkv_case(args):
    meta, w, digests = _load(args.model, args.layer, (
        "norm1.weight", "attn.qkv_proj.weight", "attn.q_norm.weight", "attn.k_norm.weight", "rope.inv_freq",
    ))
    rows, heads = args.rows, meta["num_attention_heads"]
    width, eps = meta["hidden_size"], meta["qk_norm_eps"]
    proj, qw, kw = (w["attn." + k + ".weight"] for k in ("qkv_proj", "q_norm", "k_norm"))
    if (proj.shape != (3 * heads * 128, width) or proj.dtype != mx.bfloat16
            or qw.dtype != mx.bfloat16 or kw.dtype != mx.bfloat16 or w["rope.inv_freq"].shape != (16,)):
        raise ValueError("expected H3 BF16 projections and 16 rotary frequencies")
    x = mx.random.normal((rows, width)).astype(mx.bfloat16)
    x = mx.fast.rms_norm(x, w["norm1.weight"], meta["norm_eps"])
    # Synthetic 1D positions repeated across four frequency bands.
    angles = mx.arange(rows)[:, None] * mx.tile(w["rope.inv_freq"], 4)[None]
    cos, sin = (op(angles).astype(mx.bfloat16) for op in (mx.cos, mx.sin))
    projected = x @ proj.T
    mx.eval(projected, cos, sin, qw, kw, x)
    include_projection = args.case == "project"

    @mx.compile
    def stock(qkv, qw, kw, cos, sin):
        q, k, v = [part.squeeze(1) for part in mx.split(qkv.reshape(rows, 3, heads, 128), 3, axis=1)]
        c = cos[:, None].astype(mx.float32)
        s = sin[:, None].astype(mx.float32)

        def rotate(x, weight):
            normalized = mx.fast.rms_norm(x, weight, eps).astype(mx.float32)
            a, b = mx.split(normalized, 2, axis=-1)
            return mx.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype(mx.bfloat16)

        return rotate(q, qw), rotate(k, kw), v

    def consume(q, k, v):
        if args.case != "attention":
            return q, k, v
        return mx.fast.scaled_dot_product_attention(
            *(t.transpose(1, 0, 2)[None] for t in (q, k, v)), scale=128 ** -0.5,
        )

    def baseline():
        return consume(*stock(x @ proj.T if include_projection else projected, qw, kw, cos, sin))

    def candidate():
        qkv = x @ proj.T if include_projection else projected
        return consume(*mi.h3_qkv_rope_bf16(qkv, qw, kw, cos, sin, num_heads=heads, norm_mode="mlx", eps=eps))

    def gate():
        if args.case == "attention":
            if not mx.array_equal(candidate(), baseline()).item():
                raise ValueError("attention outputs differ")
            return "Every unmasked BF16 attention output equals compiled MLX plus SDPA"
        for name, a, b in zip("QKV", candidate(), baseline(), strict=True):
            if not mx.array_equal(a, b).item():
                raise ValueError(f"{name} differs at {mx.sum(a != b).item()} elements")
        return "All Q, K and V elements equal to compiled MLX"

    scope = ("Includes the QKV projection in both arms." if include_projection
             else "Starts at the precomputed QKV tensor and excludes the projection.")
    if args.case == "attention":
        scope += " Includes unmasked scaled dot product attention after QKV preparation."
    return dict(
        shape=f"R={rows}, K={width}, H={heads}, D=128, BF16, contiguous Q/K/V, eps={eps}",
        candidate_desc="MetalInfer H3 QKV SIMD with MLX norm boundaries",
        baseline_desc="compiled MLX split, weighted RMSNorm and half-split rotation",
        candidate_fn=candidate, baseline_fn=baseline, parity_fn=gate,
        inner=max(2, min(16, (16384 if args.case == "qkv" else 6144) // rows)),
    ), digests, (scope + " Synthetic normal inputs use the layer's first RMSNorm. The position table "
                         "repeats the checkpoint's frequencies in four bands. Input preparation, "
                         "output projection and all other DiT operations are excluded.")


def _quant_case(args):
    meta, w, digests = _load(args.model, args.layer, (
        "adaln_proj.linear.weight", "adaln_proj.linear.bias", "norm2.weight",
    ))
    rows, width, eps = args.rows, meta["hidden_size"], meta["norm_eps"]
    proj = w["adaln_proj.linear.weight"]
    if (proj.shape != (18 * width, meta["time_embed_dim"]) or proj.dtype != mx.bfloat16
            or w["norm2.weight"].dtype != mx.bfloat16):
        raise ValueError("expected an H3 BF16 modulation projection with 18 slots")
    cond = mx.random.normal((2, proj.shape[1])).astype(mx.bfloat16)
    mod = (cond @ proj.T + w["adaln_proj.linear.bias"]).reshape(6, 6, width)
    row_map = (mx.arange(rows) % 6).astype(mx.uint32)
    res, branch = (mx.random.normal((rows, width)).astype(mx.bfloat16) for _ in range(2))
    inputs = (res, branch, mod, row_map, w["norm2.weight"], mod)
    mx.eval(*inputs)

    def baseline():
        residual, x = mi.h3_gate_adaln_bf16(*inputs, eps=eps)
        return residual, *mi.h3_quantize_bf16_int8_rows(x)

    def candidate():
        return mi.h3_gate_adaln_quantize_int8(*inputs, eps=eps)

    def gate():
        for name, a, b in zip(("gated residual", "quantized row", "scale"), candidate(), baseline(), strict=True):
            if not mx.array_equal(a, b).item():
                raise ValueError(f"{name} differs at {mx.sum(a != b).item()} elements")
        return "All BF16 residuals, INT8 outputs and FP32 scales equal the two-dispatch result"

    return dict(
        shape=f"R={rows}, W={width}, 6 slots, gate=2, shift=3, scale=4, BF16 to INT8, eps={eps}",
        candidate_desc="MetalInfer fused residual gate, AdaLN and row quantization",
        baseline_desc="MetalInfer BF16 residual gate and AdaLN followed by row quantization",
        candidate_fn=candidate, baseline_fn=baseline, parity_fn=gate,
        inner=max(4, min(32, 32768 // rows)),
    ), digests, ("Synthetic normal residual and branch. Two synthetic condition vectors go through the "
                 "saved AdaLN projection and give six groups of six slots. Rows cycle through the groups. "
                 "Excludes modulation projection and all remaining DiT operations.")


def _prepare(args):
    seed = 323
    mx.random.seed(seed)
    case, digests, scope = _quant_case(args) if args.case == "quant" else _qkv_case(args)

    def measure():
        result = bench._paired_abba(name=f"h3_l{args.layer}_{args.case}_r{args.rows}", blocks=40, **case)
        result.update(schema="metalinfer-h3.v1", checkpoint_sha256=digests, seed=seed, layer=args.layer,
                      scope=scope)
        return result

    return measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    cli.add_argument("--case", choices=("qkv", "project", "attention", "quant",
                                        "text_qk", "text_attention", "text_project"), default="qkv")
    cli.add_argument("--layer", type=int, default=0)
    cli.add_argument("--rows", type=int, default=1024)
    args = cli.parse_args()
    if args.rows <= 0:
        cli.error("--rows must be positive")
    if args.case.startswith("text_"):
        import bench_text_encoder

        checkpoint_bench.run(args, bench_text_encoder.__file__, bench_text_encoder.prepare)
    else:
        checkpoint_bench.run(args, __file__, _prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded MiniMax-H3 run · {exc}") from exc
