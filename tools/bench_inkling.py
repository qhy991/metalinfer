#!/usr/bin/env python3
"""Pair Inkling-2 NVFP4 or affine Q4 expert projections with stock MLX using local expert slices."""
from __future__ import annotations

import argparse

import mlx.core as mx

import metalinfer as mi
from metalinfer import bench
import checkpoint_bench

_NVFP4 = dict(bits=4, group_size=16, mode="nvfp4")
_AFFINE = dict(bits=4, group_size=64, mode="affine")
# NVFP4's global scale is expressed relative to max(E4M3) * max(E2M1).
_POST_SCALE = 1 / (448 * 6)


def _activate(raw, gate_cap, up_cap):
    values = raw.astype(mx.float32)
    g, u = values[..., ::2], values[..., 1::2]
    gate = mx.tanh(g / gate_cap) * gate_cap * mx.sigmoid(g)
    return (gate * (mx.tanh(u / up_cap) * up_cap)).astype(raw.dtype)


@mx.compile
def _scaled_activation(raw, scales, ids, gate_cap, up_cap):
    multiplier = (scales[ids] * _POST_SCALE).astype(raw.dtype)
    return _activate(raw * multiplier[..., None, None], gate_cap, up_cap)


_affine_activation = mx.compile(_activate)


def _prepare(args):
    index = checkpoint_bench.TensorIndex(args.model)
    text = index.config["text_config"]
    quant = index.config["quantization"]
    prefix = f"model.layers.{args.layer}.mlp."
    formats = []
    for name in ("experts.w13", "experts.w2"):
        override = quant.get(prefix + name, quant)
        formats.append({k: override.get(k) for k in _NVFP4})
    fmt = formats[0]
    if formats[1] != fmt or fmt not in (_NVFP4, _AFFINE):
        raise ValueError("expected two NVFP4 group-16 or two affine Q4 group-64 projections")
    affine = fmt == _AFFINE
    if args.compare_dot and affine:
        raise ValueError("--compare-dot requires NVFP4 experts")

    router, bias = index[prefix + "router_weight"], index[prefix + "router_bias"]
    count, width = router.shape
    top_k = text["num_experts_per_tok"]
    mx.random.seed(1632)
    x = mx.random.normal((args.rows, width))
    if args.correlated:
        x = x[:1] + 0.1 * x
    x = x.astype(mx.bfloat16)
    logits = x.astype(mx.float32) @ router.T
    scores = mx.sigmoid(logits)
    full_ids = mx.argsort(-(scores + bias), axis=-1)[:, :top_k]
    ids, weights = mi.route_topk(logits, bias, top_k, text["route_scale"])
    picked = mx.take_along_axis(scores, full_ids, axis=1)
    expected = picked / mx.sum(picked, axis=1, keepdims=True) * text["route_scale"]
    if not (mx.array_equal(ids, full_ids).item() and mx.allclose(weights, expected, rtol=1e-5).item()):
        raise ValueError("router disagrees with the full sort")
    original, experts, ids = checkpoint_bench.compact_routes(ids)

    def selected(name):
        return index.rows(prefix + "experts." + name, experts)

    w, s, down, ds = map(selected, ("w13.weight", "w13.scales", "w2.weight", "w2.scales"))
    if affine:
        b, db = selected("w13.biases"), selected("w2.biases")
        options = dict(group_size=64, gate_up_biases=b, down_biases=db)
    else:
        b = db = None
        scales = selected("w13.global_scale")
        options = dict(expert_scales=scales, scale_const=_POST_SCALE)
    gc, uc = text["mlp_gate_softcap"], text["mlp_up_softcap"]
    gate_cap, up_cap = mx.array(gc), mx.array(uc)
    mx.eval(x, ids, w, s, down, ds, gate_cap, up_cap)

    def stock():
        raw = mx.gather_qmm(x[:, None, None], w, s, b, rhs_indices=ids, **fmt)
        act = (_affine_activation(raw, gate_cap, up_cap) if affine else
               _scaled_activation(raw, scales, ids, gate_cap, up_cap))
        return mx.gather_qmm(act, down, ds, db, rhs_indices=ids, **fmt)

    def project(routing, fused_dot=None):
        return mi.moe_m4_swiglu_down(
            x, w, s, down, ds, ids, gate_cap=gc, up_cap=uc, routing=routing,
            fused_dot=fused_dot, **options,
        )

    def gate():
        ref = stock()
        for mode in ("shared", "direct"):
            if not mx.array_equal(project(mode), ref).item():
                raise ValueError(f"{mode} projection differs from stock MLX")
        if args.compare_dot:
            for fused in (True, False):
                if not mx.array_equal(project(args.routing, fused), ref).item():
                    raise ValueError(f"fused_dot={fused} differs from stock MLX")
        return "Full-sort router IDs match, weights within rtol 1e-5 and both projections equal stock"

    def measure():
        pattern = "correlated" if args.correlated else "independent"
        name = f"inkling2_l{args.layer}_r{args.rows}_{pattern}_{args.routing}"
        if affine:
            name += "_affine"
        precision = "affine Q4 g64" if affine else "NVFP4 g16"
        shape = (f"{pattern} synthetic BF16 inputs, R={args.rows}, E={count}, "
                 f"active={len(experts)}, top_k={top_k}, {width} x {w.shape[1] // 2}, {precision}")
        inner = max(2, 32 // args.rows)
        method = f"MetalInfer {args.routing} routing"
        if args.compare_dot:
            name += "_dot"
            result = bench._paired_abba(
                name, shape, method + " with FP4 dot FMA", method + " with separate FP4 products",
                lambda: project(args.routing, True), lambda: project(args.routing, False), gate,
                blocks=40, inner=inner, warmup=2,
            )
        else:
            result = bench._paired_abba(
                name, shape, method, "MLX gather_qmm and compiled activation",
                lambda: project(args.routing), stock, gate, blocks=40, inner=inner, warmup=2,
            )
        result.update(
            schema="metalinfer-inkling.v1", checkpoint_sha256=index.digests, seed=1632,
            quantization=fmt, expert_ids=original, active_experts=experts, routing=args.routing, layer=args.layer,
            scope=("Only selected expert slices from the local checkpoint are loaded. "
                   "Both arms use the same compact indices. This measures two projections "
                   "and capped SwiGLU, excluding the router and final weighted combination."),
        )
        return result

    return measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    cli.add_argument("--layer", type=int, default=0)
    cli.add_argument("--rows", type=int, default=1)
    cli.add_argument("--correlated", action="store_true", help="Use the first input plus 0.1 times each row")
    cli.add_argument("--routing", choices=("direct", "shared"), default="shared")
    cli.add_argument("--compare-dot", action="store_true", help="Only vary the FP4 dot arithmetic")
    args = cli.parse_args()
    if args.layer < 0 or args.rows < 1:
        cli.error("layer must be nonnegative and rows must be positive")
    checkpoint_bench.run(args, __file__, _prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded expert run · {exc}") from exc
