#!/usr/bin/env python3
"""Pair Qwen4 block FP8 or MiniCPM5 BF16 experts with selected MLX gather_mm calls."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json

import mlx.core as mx
import mlx.nn as nn

import metalinfer as mi
from metalinfer import bench
from metalinfer._moe import _block_project, _route
import checkpoint_bench


def _expand(w, scales):
    experts, n, k = w.shape
    blocks = mx.from_fp8(w, mx.float32).reshape(experts, n // 128, 128, k // 128, 128)
    return (blocks * scales[:, :, None, :, None]).reshape(w.shape).astype(mx.bfloat16)


@mx.compile
def _swiglu(g, u):
    return nn.silu(g) * u


def _bank(tensors, prefix, name, experts, fp8, *, expand=True):
    keys = [f"{prefix}experts.{expert}.{name}_proj.weight" for expert in experts]
    w = mx.stack([tensors[key] for key in keys])
    if not fp8:
        return w, None, w.swapaxes(1, 2)
    s = mx.stack([tensors[key + "_scale_inv"] for key in keys])
    return w, s, _expand(w, s).swapaxes(1, 2) if expand else None


def _selected_fp8(w, scales, ids):
    # Only for the untimed parity check. Keep duplicates and route order
    # so each pair can use its own consecutive reference index.
    flat = ids.reshape(-1)
    return _expand(w[flat], scales[flat]).swapaxes(1, 2)


def _mini_route(logits, correction, top_k, scale):
    probs = mx.sigmoid(logits)
    ids = mx.argsort(-(probs + correction), axis=-1)[:, :top_k]
    raw = mx.take_along_axis(probs, ids, axis=-1)
    return ids, raw / (mx.sum(raw, axis=-1, keepdims=True) + 1e-20) * scale


def _layer(tensors, layer, x, top_k, count, fp8, routing, correlated, synthetic, compare_decode=False):
    if fp8:
        prefix = f"model.language_model.layers.{layer}.mlp."
        router = tensors[prefix + "gate.weight"]
        logits = x.astype(mx.float32) @ router.astype(mx.float32).T
    else:
        prefix = f"model.layers.{layer}.mlp."
        if synthetic:
            # An isolated partial shard may not contain the corresponding router.
            logits = mx.random.normal((x.shape[0], count))
            if correlated:
                logits = logits[:1] + 0.1 * logits
        else:
            router = tensors[prefix + "gate.weight"].astype(mx.float32)
            correction = tensors[prefix + "gate.e_score_correction_bias"]
            logits = mx.sigmoid(x.astype(mx.float32) @ router.T) + correction
    selection = mx.argsort(-logits, axis=-1)[:, :top_k]
    original, experts, ids = checkpoint_bench.compact_routes(selection)

    g, gs, gate = _bank(tensors, prefix, "gate", experts, fp8)
    u, us, up = _bank(tensors, prefix, "up", experts, fp8)
    d, ds, down = _bank(tensors, prefix, "down", experts, fp8)
    mx.eval(x, ids, g, u, d, gate, up, down)
    hidden = g.shape[1]
    features = x[:, None, None]

    def activate():
        return _swiglu(mx.gather_mm(features, gate, rhs_indices=ids),
                       mx.gather_mm(features, up, rhs_indices=ids))

    def stock():
        return mx.gather_mm(activate(), down, rhs_indices=ids)

    def candidate(vectorized=False):
        if fp8:
            return mi.block_fp8_swiglu_down(x, g, gs, u, us, d, ds, ids, routing=routing,
                                           vectorized=vectorized)
        return mi.bf16_swiglu_down(x, g, u, d, ids, routing=routing)

    def parity():
        plan = _route(ids, len(experts), top_k) if routing == "shared" else None
        expected_act, expected_down = activate().reshape(-1, hidden), stock()
        for vectorized in ((False, True) if compare_decode else (False,)):
            act = _block_project(x, ids, g, gs, u, *((us,) if fp8 else ()), tile=2, plan=plan,
                                 vectorized=vectorized)
            for name, a, b in (("SwiGLU", act, expected_act), ("down", candidate(vectorized), expected_down)):
                if not mx.array_equal(a, b).item():
                    raise ValueError(f"{name} differs at {mx.sum(a != b).item()} elements")

    if compare_decode:
        return partial(candidate, True), candidate, parity, original, experts, hidden
    return candidate, stock, parity, original, experts, hidden


def _routed_layer(tensors, layer, top_k, count, fp8, *, selected_reference=False):
    """Project, select, evaluate and combine one resident expert bank."""
    if fp8:
        prefix = f"model.language_model.layers.{layer}.mlp."
        branch = "shared_expert."
        mix = tensors[prefix + "shared_expert_gate.weight"]
    else:
        prefix = f"model.layers.{layer}.mlp."
        branch = "shared_experts."
        correction = tensors[prefix + "gate.e_score_correction_bias"]
        scale = tensors.config["routed_scaling_factor"]
    router = tensors[prefix + "gate.weight"]
    shared = [tensors[prefix + branch + name + "_proj.weight"] for name in ("gate", "up", "down")]
    bank = partial(_bank, tensors, prefix, experts=range(count), fp8=fp8, expand=not selected_reference)
    g, gs, gate = bank("gate")
    u, us, up = bank("up")
    d, ds, down = bank("down")
    if fp8:
        mx.eval(gs, us, ds, mix)
    else:
        router = router.astype(mx.float32)
        mx.eval(correction)
    mx.eval(g, u, d, shared, router)
    if not selected_reference:
        mx.eval(gate, up, down)

    @mx.compile
    def run(x, routing, check, vectorized=False):
        fast = routing is not None
        logits = (x if fp8 else x.astype(mx.float32)) @ router.T
        if fast:
            if fp8:
                ids, scores = mi.moe_router_softmax_topk(logits, top_k)
                out = mi.block_fp8_swiglu_down(x, g, gs, u, us, d, ds, ids, routing=routing,
                                               vectorized=vectorized)
            else:
                ids, scores = mi.moe_router_sigmoid_topk(logits, correction, top_k, scale=scale)
                out = mi.bf16_swiglu_down(x, g, u, d, ids, routing=routing)
        else:
            if fp8:
                logits = logits.astype(mx.float32)
                ids = mx.argsort(-logits, axis=-1)[:, :top_k]
                selected = mx.take_along_axis(logits, ids, axis=-1)
                scores = mx.softmax(selected, axis=-1, precise=True).astype(mx.bfloat16)
            else:
                ids, scores = _mini_route(logits, correction, top_k, scale)
            features = x[:, None, None]
            if selected_reference:
                gate_t = _selected_fp8(g, gs, ids)
                up_t = _selected_fp8(u, us, ids)
                down_t = _selected_fp8(d, ds, ids)
                ref_ids = mx.arange(ids.size, dtype=mx.uint32).reshape(ids.shape)
            else:
                gate_t, up_t, down_t, ref_ids = gate, up, down, ids
            act = _swiglu(mx.gather_mm(features, gate_t, rhs_indices=ref_ids),
                          mx.gather_mm(features, up_t, rhs_indices=ref_ids))
            out = mx.gather_mm(act, down_t, rhs_indices=ref_ids)
            scaled = out[:, :, 0].astype(mx.float32) * scores[:, :, None].astype(mx.float32)
            combined = mx.sum(scaled, axis=1).astype(mx.bfloat16)
        if fast and x.shape[0] == 1:
            act = mi.swiglu_gemv(shared[0], shared[1], x)
        else:
            act = _swiglu(x @ shared[0].T, x @ shared[1].T)
        shared_out = act @ shared[2].T
        if fast:
            result = mi.moe_combine_shared(out, scores, shared_out, x @ mix.T if fp8 else None)
            if check:
                combined = mi.moe_combine_shared(out, scores, mx.zeros_like(shared_out))
        else:
            result = combined + (mx.sigmoid(x @ mix.T) * shared_out if fp8 else shared_out)
        return (ids, scores, out, combined, shared_out, result) if check else result

    return run


def _routed(tensors, args, x, top_k, count, seed, fp8, indices):
    digests = dict(tensors.digests)
    # Holding all 40 raw FP8 banks and a second expanded BF16 copy at
    # the same time exceeds the local 96 GiB machine. The routing pair
    # uses the same complete raw weights on both sides.
    selected_reference = fp8 and args.all_layers
    runs = []
    for i in indices:
        tensors.digests.clear()
        runs.append(_routed_layer(tensors, i, top_k, count, fp8, selected_reference=selected_reference))
        hashes = json.dumps(tensors.digests, sort_keys=True, separators=(",", ":")).encode()
        digests[f"layer_{i}"] = hashlib.sha256(hashes).hexdigest()
        if args.all_layers:
            tensors.release_shards()
    mx.eval(x)

    baseline = "direct" if args.compare_routing else args.routing if args.compare_decode else None
    arms = [(args.routing, args.compare_decode)]
    if baseline is not None:
        arms.append((baseline, False))

    def sweep(routing, vectorized=False):
        if len(runs) == 1:
            return partial(runs[0], x, routing, False, vectorized)
        return lambda: [run(x, routing, False, vectorized) for run in runs]

    def check():
        names = ("routes", "scores", "expert rows", "combined", "shared", "result")
        for i, run in zip(indices, runs, strict=True):
            expected = run(x, None, True)
            ref = run(x, None, False)
            for route, vectorized in arms:
                actual = run(x, route, True, vectorized)
                for name, a, b in zip(names, actual, expected, strict=True):
                    if not mx.array_equal(a, b).item():
                        raise ValueError(f"layer {i} {route} {vectorized=} {name} differ at {mx.sum(a != b).item()} elements")
                if not mx.array_equal(ref, run(x, route, False, vectorized)).item():
                    raise ValueError(f"layer {i} {route} {vectorized=} compiled output mismatch")
        return "Expert IDs, scores, expert rows, weighted reduction, shared expert and final output equal MLX"

    def measure():
        family = "qwen4" if fp8 else "minicpm5_moe"
        scope = ("Selected softmax, gated shared expert and E4M3 weights expanded before timing in MLX."
                 if fp8 else "FP32 router, sigmoid selection with correction, normalized original scores "
                 "times the configured scale and a BF16 shared expert.")
        if selected_reference:
            scope = ("Both timed paths keep the complete E4M3 banks. Only the untimed MLX check expands "
                     "the selected matrices to BF16 in route order, one layer at a time.")
        pattern = "correlated" if args.correlated else "independent"
        key = f"all{len(runs)}" if args.all_layers else f"l{args.layer}"
        name = f"{family}_{key}_r{args.rows}_routed_{pattern}_{args.routing}"
        control = "compiled MLX stable sort, selected weights, BF16 gather_mm and FP32 sum"
        weights = "block FP8" if fp8 else "BF16"
        if baseline is not None:
            control = f"same compiled MetalInfer operators with {baseline} routing"
            scope += " Both arms verified independently against MLX."
        if args.compare_decode:
            name += "_vector"
            control += " and scalar E4M3 decoding"
            weights = "vectorized block FP8"
            scope += " The candidate decodes four adjacent E4M3 codes together."
        if args.compare_routing:
            name += "_vs_direct"
            scope += " Only the candidate builds a slot plan."
        elif args.compare_decode:
            name += "_vs_scalar"
        result = bench._paired_abba(
            name, f"{len(runs)} independent layers, R={args.rows}, E={count}, top_k={top_k}, K={x.shape[1]}, {pattern}",
            f"compiled MetalInfer top-k, {weights} projections, {args.routing} routing and combine",
            control, sweep(*arms[0]), sweep(baseline), check,
            blocks=40, inner=max(2, 64 // (args.rows * len(runs))),
        )
        result.update(
            schema="metalinfer-qwen4.v1" if fp8 else "metalinfer-minicpm5-moe.v1",
            checkpoint_sha256=digests, seed=seed, routing=args.routing, case="routed",
            rows=args.rows, experts=count, top_k=top_k,
            scope=(f"MoE operators on synthetic BF16 rows. {scope} Both arms include the full bank, router, "
                   "expert projections, FP32 weighted reduction and shared branch. Excludes other model work."),
        )
        if args.all_layers:
            result["layers"] = list(indices)
        else:
            result["layer"] = args.layer
        if not fp8:
            result["routed_scaling_factor"] = tensors.config["routed_scaling_factor"]
        if selected_reference:
            result["reference_expansion"] = "selected_for_parity"
        if args.compare_routing:
            result["baseline_routing"] = "direct"
        if args.compare_decode:
            result.update(vectorized=True, baseline_vectorized=False)
        return result

    return measure


def _prepare(args):
    tensors = checkpoint_bench.TensorIndex(args.model, shard=args.shard)
    text = tensors.config.get("text_config", tensors.config)
    quant = tensors.config.get("quantization_config", text.get("quantization_config", {}))
    fp8 = text["model_type"] == "qwen4_moe_text"
    if args.compare_decode and not fp8:
        raise ValueError("--compare-decode requires Qwen4 block FP8")
    if fp8:
        if quant.get("quant_method") != "fp8" or quant.get("weight_block_size") != [128, 128]:
            raise ValueError("expected Qwen4 MoE FP8 with 128 by 128 blocks")
        count = text["num_experts"]
    elif text["model_type"] == "minicpm5_moe" and text["hidden_act"] == "silu":
        count = text["n_routed_experts"]
    else:
        raise ValueError("expected Qwen4 block FP8 or MiniCPM5 MoE with SiLU")
    n_layers = text["num_hidden_layers"]
    first = 0 if fp8 else text.get("first_k_dense_replace", 0)
    if args.layer is None:
        args.layer = first
    if not first <= args.layer < n_layers:
        raise ValueError("layer index out of bounds")
    width, top_k = text["hidden_size"], text["num_experts_per_tok"]
    seed = 821
    mx.random.seed(seed)
    x = mx.random.normal((args.rows, width))
    if args.correlated:
        x = x[:1] + 0.1 * x
    x = x.astype(mx.bfloat16)
    if args.shard and (args.routed or args.all_layers):
        raise ValueError("a partial shard supports one projection-only layer")
    if not fp8 and not args.shard and (
            text.get("n_group", 1) != 1 or text.get("topk_group", 1) != 1
            or not text.get("norm_topk_prob", True) or text.get("n_shared_experts") != 1):
        raise ValueError("expected one group, normalized top-k weights and one shared expert")
    indices = range(first, n_layers) if args.all_layers else [args.layer]
    if args.routed:
        if fp8 and args.all_layers and not (args.compare_routing or args.compare_decode):
            raise ValueError("use --compare-decode or --routing shared --compare-routing for all Qwen4 layers or "
                             "--layer N for the expanded BF16 baseline")
        return _routed(tensors, args, x, top_k, count, seed, fp8, indices)
    ops, routes = [], {}
    digests = dict(tensors.digests)
    for i in indices:
        tensors.digests.clear()
        candidate, stock, parity, original, experts, hidden = _layer(
            tensors, i, x, top_k, count, fp8, args.routing, args.correlated, bool(args.shard),
            compare_decode=args.compare_decode,
        )
        ops.append((candidate, stock, parity))
        routes[i] = dict(expert_ids=original, active_experts=experts)
        if args.all_layers:
            # Record one reproducible digest over this layer's sorted map
            # of tensor names to raw-byte hashes, without saving any weights.
            hashes = json.dumps(tensors.digests, sort_keys=True, separators=(",", ":")).encode()
            digests[f"layer_{i}"] = hashlib.sha256(hashes).hexdigest()
            tensors.release_shards()
        else:
            digests.update(tensors.digests)
    key = f"all{len(ops)}" if args.all_layers else f"l{args.layer}"
    if not fp8 and not args.shard:
        key += "_router"
    label = (f"{len(ops)} independent layers" if args.all_layers else f"active={len(experts)}")
    inner = max(4 if args.rows == 1 else 2, 32 // (args.rows * len(ops)))

    def check():
        for i, (_, _, gate) in zip(indices, ops):
            try:
                gate()
            except ValueError as exc:
                raise ValueError(f"layer {i}: {exc}") from exc
        return f"All SwiGLU activations and down projections exactly equal BF16 gather_mm in {len(ops)} layer(s)"

    def sweep(arm):
        if len(ops) == 1:
            return ops[0][arm]
        functions = [pair[arm] for pair in ops]
        return lambda: [fn() for fn in functions]

    def measure():
        model = "qwen4" if fp8 else "minicpm5_moe"
        fmt = "block_fp8" if fp8 else "bf16"
        pattern = "correlated" if args.correlated else "independent"
        name = f"{model}_{key}_r{args.rows}_{fmt}"
        if not fp8 or args.correlated or args.routing != "direct":
            name += f"_{pattern}_{args.routing}"
        weights = "E4M3 weights, FP32 scales per 128x128 tile" if fp8 else (
            "BF16 weights, synthetic router scores" if args.shard else "BF16 weights, corrected sigmoid router")
        variant = f"MetalInfer {fmt} projections and SwiGLU, {args.routing}"
        fmt_ref = "pre-expanded BF16" if fp8 else "BF16"
        control = f"MLX gather_mm on {fmt_ref} and compiled SwiGLU"
        if args.compare_decode:
            name += "_vector_vs_scalar"
            control = f"{variant}, scalar E4M3"
            variant += ", vector E4M3"
        result = bench._paired_abba(
            name, f"R={args.rows}, E={count}, {label}, top_k={top_k}, K={width}, H={hidden}, {weights}, {pattern}",
            variant, control, sweep(0), sweep(1), check, blocks=40, inner=inner,
        )
        if args.compare_decode:
            detail = "Both arms use the same FP8 codes, scales and routes. Only the untimed check expands weights."
            result.update(case="fp8_decode", rows=args.rows, experts=count, top_k=top_k,
                          vectorized=True, baseline_vectorized=False)
        elif fp8:
            detail = "The baseline expands selected weights to BF16 before timing."
        elif args.shard:
            detail = "Router scores are synthetic. Selected BF16 weights come from the local shard."
        else:
            detail = "The checkpoint router and its correction select the experts before timing."
        result.update(
            schema="metalinfer-qwen4.v1" if fp8 else "metalinfer-minicpm5-moe.v1",
            checkpoint_sha256=digests, seed=seed, routes=routes, layers=len(ops), routing=args.routing,
            scope=(f"Independent expert projections on a synthetic BF16 input. {detail} "
                   "Both arms include gate, up, SwiGLU and down. Shared routing includes slot construction. "
                   "Excludes expert selection, shared experts, weighting, combination and all other model work."),
        )
        return result

    return measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--layer", type=int, help="Default to the first MoE layer")
    group.add_argument("--all-layers", action="store_true", help="Sweep all layers with independent routes")
    cli.add_argument("--rows", type=int, default=1)
    cli.add_argument("--shard", help="Use only this local safetensors filename instead of an index")
    cli.add_argument("--routing", choices=("direct", "shared"), default="direct")
    cli.add_argument("--routed", action="store_true", help="Time router, full bank, weighted sum and shared expert")
    cli.add_argument("--compare-routing", action="store_true",
                     help="Pair shared and direct MetalInfer routing, checking both against MLX")
    cli.add_argument("--compare-decode", action="store_true",
                     help="Pair four-code and scalar FP8 projection kernels, checking both against MLX")
    cli.add_argument("--correlated", action="store_true", help="Use the first row plus 0.1 times each row")
    args = cli.parse_args()
    if args.rows < 1:
        cli.error("--rows must be positive")
    if args.compare_routing and (not args.routed or args.routing != "shared"):
        cli.error("--compare-routing requires --routed --routing shared")
    checkpoint_bench.run(args, __file__, _prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded expert run · {exc}") from exc
