#!/usr/bin/env python3
"""Paired Qwen4 operator measurements using local checkpoint weights."""
from __future__ import annotations

import argparse
from functools import partial
import math

import mlx.core as mx
import mlx.nn as nn

import metalinfer as mi
from metalinfer import bench
from metalinfer._qsa import _qsa_splits
import checkpoint_bench


def _hyper(text, rows, *, add=False):
    eps = text["rms_norm_eps"]
    if (text["hc_count"], text["hc_lowrank"], text["hidden_size"]) != (4, 256, 2048):
        raise ValueError("hyper requires four 2048-wide streams and rank 256")

    def inputs(load, x):
        target = "mlp" if add else "attn"

        def weight(key):
            return load(f"{target}_hyper_connection.{key}.weight")
        scale = 1 + weight("hc_norm").astype(mx.float32)
        matrices = (scale, weight("input_mix_weight_down"), weight("block_inject_weight"), weight("input_mix_weight_up"))
        if add:
            previous = 1 + load("attn_hyper_connection.hc_norm.weight").astype(mx.float32)
            norm = mx.fast.rms_norm(x.astype(mx.float32).reshape(-1, 2048), None, eps)
            norm = (norm.reshape(x.shape) * previous).astype(x.dtype)
            gates = 2 * mx.sigmoid((norm @ load("attn_hyper_connection.block_inject_weight.weight").T) / 4)
            return x, branch, gates, *matrices
        return x, *matrices

    def baseline(x, scale, down, inject, up):
        norm = mx.fast.rms_norm(x.astype(mx.float32).reshape(-1, 2048), None, eps)
        norm = (norm.reshape(x.shape) * scale).astype(x.dtype)
        act = nn.silu((norm @ down.T) / 4)
        gate = 2 * mx.sigmoid((norm @ inject.T) / 4)
        p = mx.split(mx.sigmoid(act @ up.T) * norm, 4, axis=-1)
        return (p[0] + p[1] + p[2] + p[3]) * 0.25, gate

    if add:
        branch = mx.random.normal((rows, 2048)).astype(mx.bfloat16)

        def add_baseline(x, value, gates, *weights):
            delta = value[:, None, :] * gates[:, :, None]
            new = x + delta.reshape(x.shape)
            return new, *baseline(new, *weights)

        return (inputs, partial(mi.hyper_add_read, eps=eps), add_baseline,
                "gated BF16 residual update and MLP four-stream read with precomputed branch and attention gates")
    return (inputs, partial(mi.hyper_read, eps=eps), baseline,
            "four-stream attention hyper-connection read with injection gates and mix")


def _router(text, rows, project):
    k = text["num_experts_per_tok"]

    def inputs(load, x):
        router = load("mlp.gate.weight")
        return (x, router) if project else (x @ router.T,)

    def baseline(x, router=None):
        logits = (x @ router.T if project else x).astype(mx.float32)
        ids = mx.argsort(-logits, axis=-1)[:, :k]
        selected = mx.take_along_axis(logits, ids, axis=-1)
        return ids, mx.softmax(selected, axis=-1, precise=True).astype(mx.bfloat16)

    def candidate(x, router=None):
        return mi.moe_router_softmax_topk(x @ router.T if project else x, k)

    boundary = "including" if project else "excluding"
    return inputs, candidate, baseline, f"stable top {k} and selected softmax over {text['num_experts']} experts, {boundary} projection"


def _indexer(text, rows):
    ratio = text["indexer_compress_ratio"]
    eps = text["rms_norm_eps"]
    if rows < ratio or rows % ratio:
        raise ValueError("indexer expects a positive multiple of the compression ratio")

    def inputs(load, x):
        def weight(key):
            return load(f"self_attn.indexer.{key}.weight")

        q, k = mx.split(x @ weight("index_qk_proj").T, [512], axis=-1)

        def normalize(t, w):
            scale = 1 + weight(w).astype(mx.float32)
            return (mx.fast.rms_norm(t.astype(mx.float32), None, eps) * scale).astype(mx.bfloat16)

        q = normalize(q.reshape(rows, 4, 128), "q_layernorm").transpose(1, 0, 2)
        k = normalize(k, "k_layernorm").reshape(-1, ratio, 128).mean(axis=1)
        return mx.contiguous(q), mx.contiguous(k)

    def baseline(q, k):
        dots = q.astype(mx.float32) @ k.astype(mx.float32).T
        scores = mx.sum(mx.maximum(dots, 0), axis=0) / math.sqrt(128)
        mask = mx.arange(k.shape[0]) < ((mx.arange(rows) + 1) // ratio)[:, None]
        return (mx.where(mask, scores, mx.finfo(mx.float32).min),)

    def candidate(q, k):
        return (mi.qsa_indexer_scores(q, k, compression=ratio),)

    return inputs, candidate, baseline, f"four-head FP32 causal scores with {rows // ratio} pooled keys, excluding input preparation"


def _stock_mask(scores, top_k, tail=0):
    valid = mx.isfinite(scores) & (scores > mx.finfo(mx.float32).min)
    if top_k < scores.shape[1]:
        ranked = mx.argsort(-scores, axis=-1)[:, :top_k]
        selected = mx.put_along_axis(mx.zeros(scores.shape, mx.bool_), ranked, mx.array(True), axis=-1)
        valid = valid & selected
    mask = mx.repeat(valid, 4, axis=-1)
    if tail:
        mask = mx.concatenate([mask, mx.ones((scores.shape[0], tail), mx.bool_)], axis=-1)
    return mask


def _mask(text, rows, *, top_k, include_scores):
    prepare, score, reference, scope = _indexer(text, rows)
    if text["indexer_compress_ratio"] != 4 or not 1 <= top_k <= rows // 4 <= 32768:
        raise ValueError("mask requires 1 <= --top-k <= rows/4 <= 32768")

    def inputs(load, x):
        pair = prepare(load, x)
        return pair if include_scores else reference(*pair)

    def baseline(*args):
        scores, = reference(*args) if include_scores else args
        return (_stock_mask(scores, top_k),)

    def candidate(*args):
        scores, = score(*args) if include_scores else args
        return (mi.qsa_block_mask(scores, top_k),)

    source = scope if include_scores else f"precomputed FP32 scores over {rows // 4} pooled keys"
    return inputs, candidate, baseline, f"{source}, stable top {top_k} blocks expanded to a Boolean token mask"


def _rotation(text, rows):
    theta = text["rope_parameters"]["rope_theta"]
    return mx.arange(rows, dtype=mx.uint32), theta ** (-mx.arange(32, dtype=mx.float32) / 32)


def _rotate(x, scale, positions, frequencies, eps):
    x = mx.fast.rms_norm(x.astype(mx.float32), scale, eps).astype(mx.bfloat16)
    angle = positions[:, None, None].astype(mx.float32) * frequencies
    c, s = mx.cos(angle), mx.sin(angle)
    a, b = x[..., :32].astype(mx.float32), x[..., 32:64].astype(mx.float32)
    return mx.concatenate([a * c - b * s, a * s + b * c, x[..., 64:]], axis=-1).astype(mx.bfloat16)


def _qk(text, rows):
    eps = text["rms_norm_eps"]
    hq, hk = text["num_attention_heads"], text["num_key_value_heads"]

    def inputs(load, x):
        def weight(key):
            return load(f"self_attn.{key}.weight")
        q = (x @ weight("q_proj").T).reshape(rows, hq, 512)
        k = (x @ weight("k_proj").T).reshape(rows, hk, 256)
        sq = 1 + weight("q_norm").astype(mx.float32)
        sk = 1 + weight("k_norm").astype(mx.float32)
        return q, k, sq, sk, *_rotation(text, rows)

    def baseline(q, k, sq, sk, positions, frequencies):
        return tuple(mx.contiguous(_rotate(x, w, positions, frequencies, eps).swapaxes(0, 1)[None])
                     for x, w in ((q[..., :256], sq), (k, sk)))

    def candidate(*args):
        return mi.qsa_prep_qk(*args, eps=eps)

    return inputs, candidate, baseline, "Q/K RMSNorm, 64-channel partial RoPE and contiguous head-major outputs, excluding projections"


def _decode(text, rows, *, top_k=None):
    eps = text["rms_norm_eps"]
    n, tail = divmod(rows, 4)
    if n < 1 or text["indexer_compress_ratio"] != 4:
        raise ValueError("decode requires at least one complete four-token block")
    if top_k is not None and not 1 <= top_k <= n <= 32768:
        raise ValueError("decode_mask requires 1 <= --top-k <= rows/4 <= 32768")

    def inputs(load, x):
        def weight(key):
            return load(f"self_attn.indexer.{key}.weight")
        q, k = mx.split(x @ weight("index_qk_proj").T, [512], axis=-1)
        sq = 1 + weight("q_layernorm").astype(mx.float32)
        sk = 1 + weight("k_layernorm").astype(mx.float32)
        pos, freq = _rotation(text, rows)
        keys = _rotate(k[:, None], sk, pos, freq, eps)[:4 * n]
        pooled = keys.reshape(n, 4, 128).mean(axis=1)
        return mx.contiguous(q[-1].reshape(4, 128)), pooled, sq, pos[-1:], freq

    def baseline(q, keys, sq, pos, freq):
        rotated = _rotate(q[None], sq, pos, freq, eps)[0]
        dots = rotated.astype(mx.float32) @ keys.astype(mx.float32).T
        scores = mx.sum(mx.maximum(dots, 0), axis=0, keepdims=True) / math.sqrt(128)
        return (scores if top_k is None else _stock_mask(scores, top_k, tail),)

    def candidate(*args):
        scores = mi.qsa_decode_scores(*args, eps=eps)
        return (scores if top_k is None else mi.qsa_block_mask(scores, top_k, tail=tail),)

    scope = f"last index query, RMSNorm, partial RoPE and scoring against {n} precomputed BF16 pooled keys"
    if top_k is not None:
        scope += f", stable top {top_k} blocks and Boolean mask with {tail} extra tokens"
    return inputs, candidate, baseline, scope


def _attention(text, rows, *, top_k=None, include_index=False):
    hq, hk = text["num_attention_heads"], text["num_key_value_heads"]
    if (hq, hk, text["head_dim"]) != (16, 2, 256) or not 1024 <= rows <= 131075:
        raise ValueError("attention requires 16:2 heads of width 256 and 1024..131075 keys")
    eps = text["rms_norm_eps"]
    splits = _qsa_splits(rows)
    if top_k is not None:
        prepare, select, reference, _ = _decode(text, rows, top_k=top_k)

    def inputs(load, x):
        def weight(key):
            return load(f"self_attn.{key}.weight")
        pos, freq = _rotation(text, rows)
        proj = (x[-1:] @ weight("q_proj").T).reshape(1, hq, 512)
        raw = (x @ weight("k_proj").T).reshape(rows, hk, 256)
        sq = 1 + weight("q_norm").astype(mx.float32)
        sk = 1 + weight("k_norm").astype(mx.float32)
        q = _rotate(proj[..., :256], sq, pos[-1:], freq, eps)
        k = _rotate(raw, sk, pos, freq, eps)
        v = (x @ weight("v_proj").T).reshape(rows, hk, 256)
        tensors = tuple(mx.contiguous(t.swapaxes(0, 1)[None]) for t in (q, k, v))
        if top_k is None:
            return *tensors, proj
        index = prepare(load, x)
        return *tensors, proj, *(index if include_index else reference(*index))

    def baseline(q, k, v, proj, *extra):
        mask = None
        if top_k is not None:
            mask, = reference(*extra) if include_index else extra
            mask = mask.reshape(1, 1, 1, rows)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
        return ((y.reshape(1, hq, 256) * mx.sigmoid(proj[..., 256:])).reshape(1, 1, -1),)

    def candidate(q, k, v, proj, *extra):
        mask = None
        if top_k is not None:
            mask, = select(*extra) if include_index else extra
        return (mi.qsa_gated_attention(q, k, v, proj, mask, splits=splits),)

    scope = f"one BF16 query, contiguous KV, gated 16:2 SDPA with {splits} splits"
    if top_k is not None:
        scope += f", top {top_k} blocks, " + ("including index query scoring and selection" if include_index else "precomputed mask")
    return inputs, candidate, baseline, scope


def _gdn(text, rows, *, project=False, recurrence=False, gates=False):
    from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_update, normalize_qk

    hk, hv = text["linear_num_key_heads"], text["linear_num_value_heads"]
    if (text["linear_conv_kernel_dim"], text["linear_key_head_dim"], text["linear_value_head_dim"],
            text["output_gate_type"], text["hidden_act"]) != (4, 128, 128, "sigmoid", "silu"):
        raise ValueError("expected Qwen4 GDN with four taps, 128-wide heads and sigmoid output")
    channels = (2 * hk + hv) * 128
    eps = text["rms_norm_eps"]

    def projections(x, qkv, z, a, b):
        return x @ qkv.T, (x @ z.T).reshape(1, rows, hv, 128), x @ a.T, x @ b.T

    def prepare(load, x):
        def get(name):
            return load("linear_attn." + name)

        taps = get("conv1d.weight").swapaxes(1, 2)
        history = mx.random.normal((1, 3, channels)).astype(mx.bfloat16)
        state = mx.random.normal((1, hv, 128, 128)) * 0.01
        params = (history, taps, state, get("A_log"), get("dt_bias"), get("norm.weight"))
        inputs = (x[None], *(get("in_proj_" + k + ".weight") for k in ("qkv", "z", "a", "b")))
        if project:
            return *params, *inputs, get("out_proj.weight")
        if gates:
            x, qkv, z, a, b = inputs
            return *params, x, x @ qkv.T, (x @ z.T).reshape(1, 1, hv, 128), a, b
        if recurrence:
            qkv, _, a, b = projections(*inputs)
            values = mi.gdn_prefill_inputs(qkv, a, b, history, taps, params[3], params[4], variant="qwen4")
            return *values[:5], state
        return *params, *projections(*inputs)

    def recurrent(*operands):
        return mi.gated_delta_prefill(*operands, lanes=8)

    if gates:
        if rows != 1:
            raise ValueError("gdn_gates expects one row")

        def step(inline, history, taps, state, rate, bias, norm, x, qkv, z, a, b):
            if not inline:
                a, b = x @ a.T, x @ b.T
            return mi.gdn_decode_step(qkv, z, a, b, history, taps, state, rate, bias, norm,
                                      eps=eps, variant="qwen4", gate_input=x if inline else None)

        return (prepare, partial(step, True), partial(step, False),
                "GDN decode with inline versus separate A/B projections, QKV and Z precomputed, "
                "excluding the final output projection")

    if recurrence:
        def stock(*operands):
            y, next_state = gated_delta_kernel(*operands)
            return y.astype(mx.bfloat16), next_state

        return (prepare, recurrent, stock,
                f"GDN recurrence on precomputed operands, Hk={hk}, Hv={hv}, FP32 Q/K and state, "
                "eight lanes per state row, BF16 output, excluding projections, convolution and output gate")

    def run(fused, history, taps, state, rate, bias, norm, *inputs):
        qkv, z, a, b = projections(*inputs[:-1]) if project else inputs
        if fused and rows == 1:
            y, history, state = mi.gdn_decode_step(
                qkv, z, a, b, history, taps, state, rate, bias, norm, eps=eps, variant="qwen4")
        elif fused:
            q, k, v, g, beta, history = mi.gdn_prefill_inputs(
                qkv, a, b, history, taps, rate, bias, variant="qwen4")
            y, state = recurrent(q, k, v, g, beta, state)
            y = mi.gdn_output(y, z, norm, eps=eps, variant="qwen4")
        else:
            window = mx.concatenate([history, qkv], axis=1)
            history = mx.contiguous(window[:, -3:])
            conv = nn.silu(mx.conv1d(window, taps, groups=channels))
            q, k, v = mx.split(conv.reshape(1, rows, -1, 128), [hk, 2 * hk], axis=2)
            q, k = normalize_qk(q.astype(mx.float32), k.astype(mx.float32), inv_scale=128**-0.5, eps=1e-6)
            y, state = gated_delta_update(q, k, v, a.astype(mx.float32), b, rate, bias, state)
            y = mx.fast.rms_norm(y.astype(mx.bfloat16), norm, eps)
            y = (y * mx.sigmoid(z.astype(mx.float32))).astype(mx.bfloat16)
        if project:
            y = y.reshape(1, rows, -1) @ inputs[-1].T
        return y, history, state

    scope = ("including QKV, Z, A, B and output projections" if project
             else "starting from QKV, Z, A and B, excluding the output projection")
    return (prepare, partial(run, True), partial(run, False),
            f"GDN with {hk} key heads, {hv} value heads, FP32 Q/K and state, sigmoid gate, {scope}")


_CASES = {"hyper": _hyper, "hyper_add": partial(_hyper, add=True), "router": partial(_router, project=False),
          "gdn": _gdn, "gdn_project": partial(_gdn, project=True),
          "gdn_recurrence": partial(_gdn, recurrence=True),
          "gdn_gates": partial(_gdn, gates=True),
          "router_project": partial(_router, project=True), "indexer": _indexer,
          "qk": _qk, "decode_scores": _decode, "decode_mask": _decode,
          "attention": _attention, "attention_mask": _attention,
          "sparse_step": partial(_attention, include_index=True),
          "mask": partial(_mask, include_scores=False), "index_mask": partial(_mask, include_scores=True)}
_MASKS = {"mask", "index_mask", "decode_mask", "attention_mask", "sparse_step"}
_FULL_ATTENTION = {"indexer", "qk", "decode_scores", "attention", *_MASKS}
_VOCAB = ("packed_logits", "head")


def _vocab(tensors, text, args):
    if args.all_layers or args.layer is not None:
        raise ValueError("the output projection is shared across the model, omit layer selection")
    weight = tensors["lm_head.weight"]
    vocab, width = text["vocab_size"], text["hidden_size"]
    if weight.dtype != mx.bfloat16 or weight.shape != (vocab, width):
        raise ValueError("expected a BF16 output matrix matching the text configuration")
    seed = 475
    mx.random.seed(seed)
    inputs = [mx.random.normal((1, 1, width)).astype(mx.bfloat16) for _ in range(args.rows)]
    mx.eval(inputs)
    if args.case == "head":
        projection = mi.GreedyHead(weight, implementation="screen")
        metadata = dict(head_nbytes=projection.nbytes, head_bits=projection.bits,
                        grouped_columns=projection.grouped)
        candidate = f"{projection.bits}-bit screening and exact BF16 argmax"
        baseline = "MLX BF16 matvec and argmax"
        scope = f"One greedy ID per input, excluding {projection.nbytes} bytes of prepared buffers."
    else:
        projection, metadata = checkpoint_bench.prepare_packed(
            lambda: mi.LosslessBF16(weight), lambda op: op.nbytes,
        )
        candidate = "LosslessBF16"
        baseline = "MLX BF16 matvec"
        scope = (f"All logits, excluding {projection.nbytes} bytes of prepared weights. "
                 f"Peak additional active MLX memory was {metadata['pack_peak_nbytes']} bytes.")

    def fast():
        return [projection(x) for x in inputs]

    def stock():
        outputs = [x @ weight.T for x in inputs]
        return [mx.argmax(y, axis=-1) for y in outputs] if args.case == "head" else outputs

    def gate():
        for i, (got, expected) in enumerate(zip(fast(), stock(), strict=True)):
            if not mx.array_equal(got, expected).item():
                raise ValueError(f"output mismatch at row {i}")
        return f"All {args.rows} projections match MLX elementwise"

    def measure():
        result = bench._paired_abba(
            f"qwen4_r{args.rows}_{args.case}", f"{args.rows} independent BF16 rows, V={vocab}, H={width}",
            candidate, baseline, fast, stock, gate, blocks=40, inner=max(1, 32 // args.rows),
        )
        result.update(
            **metadata, schema="metalinfer-qwen4.v1", checkpoint_sha256=tensors.digests,
            case=args.case, seed=seed, rows=args.rows, hidden_size=width, vocab=vocab, generated_ids=0,
            scope="One sweep of independent synthetic normal inputs at the output projection. " + scope,
        )
        return result

    return measure


def _prepare(args):
    tensors = checkpoint_bench.TensorIndex(args.model)
    text = tensors.config["text_config"]
    if text["model_type"] != "qwen4_moe_text":
        raise ValueError("expected Qwen4 MoE text weights")
    if args.case in _VOCAB:
        return _vocab(tensors, text, args)
    rows = args.rows
    options = {"top_k": args.top_k} if args.case in _MASKS else {}
    prepare, candidate, baseline, scope = _CASES[args.case](text, rows, **options)
    layers = list(range(text["num_hidden_layers"]))
    if args.case in _FULL_ATTENTION:
        layers = [i for i in layers if text["layer_types"][i] == "full_attention"]
    elif args.case in ("gdn", "gdn_project", "gdn_recurrence", "gdn_gates"):
        layers = [i for i in layers if text["layer_types"][i] == "linear_attention"]
    if not layers:
        raise ValueError(f"no compatible layer for {args.case}")
    if not args.all_layers:
        layer = layers[0] if args.layer is None else args.layer
        if layer not in layers:
            raise ValueError(f"layer {layer} is incompatible with {args.case}")
        layers = [layer]

    seed = 475
    mx.random.seed(seed)
    hyper = args.case in ("hyper", "hyper_add")
    width = text["hidden_size"] * (4 if hyper else 1)
    x = mx.random.normal((rows, width)).astype(mx.bfloat16)
    groups = []
    for i in layers:
        prefix = f"model.language_model.layers.{i}."
        values = prepare(lambda key: tensors[prefix + key], x)
        mx.eval(*values)
        groups.append(values)

    candidate, baseline = mx.compile(candidate), mx.compile(baseline)

    def arm(compiled):
        if len(groups) == 1:
            return partial(compiled, *groups[0])
        return lambda: [compiled(*group) for group in groups]

    fast = arm(candidate)
    stock = arm(baseline)

    def gate():
        max_error = 0
        for i, values in zip(layers, groups):
            actual = candidate(*values)
            expected = baseline(*values)
            for a, b in zip(actual, expected, strict=True):
                if args.case in ("indexer", "decode_scores"):
                    if not mx.allclose(a, b, rtol=1e-5, atol=2e-5).item():
                        raise ValueError(f"layer {i} score mismatch")
                    max_error = max(max_error, mx.max(mx.abs(a - b)).item())
                    if not mx.array_equal(a == mx.finfo(mx.float32).min, b == mx.finfo(mx.float32).min).item():
                        raise ValueError(f"layer {i} mask mismatch")
                    a, b = [mx.argsort(-v, axis=-1)[:, :8] for v in (a, b)]
                if not mx.array_equal(a, b).item():
                    raise ValueError(f"layer {i} mismatch at {mx.sum(a != b).item()} elements")
        if args.case in ("indexer", "decode_scores"):
            return f"Masks and first eight block IDs match, maximum absolute score error {max_error:.8g}"
        return "All outputs equal stock MLX elementwise"

    def measure():
        key = f"all{len(layers)}" if args.all_layers else f"l{layers[0]}"
        name = f"qwen4_{key}_r{rows}_{args.case}"
        if args.case in _MASKS:
            name += f"_k{args.top_k}"
        shape = f"{len(layers)} independent layers, R={rows}, input width={width}, BF16, {scope}"
        inner = max(2, 32 // len(layers))
        if args.case == "decode_mask" or (args.case == "sparse_step" and rows < 16384):
            # The short decode arms can finish in a fraction of a
            # millisecond. Queue more complete sweeps in each sample.
            inner = max(2, 128 // len(layers))
        if args.case in ("indexer", "mask", "index_mask"):
            inner = max(2, min(inner, 2**24 // (rows * rows // 4 * len(layers))))
        if args.case == "qk":
            inner = max(2, min(inner, 2**24 // (rows * 4608 * len(layers))))
        if hyper and rows > 1:
            inner = max(2, min(640 // len(layers), 32768 // (rows * len(layers))))
        reference = "compiled MLX primitives"
        if args.case == "gdn_gates":
            reference = "compiled MLX A/B projections and MetalInfer GDN decode"
        if args.case in ("gdn", "gdn_project", "gdn_recurrence"):
            import mlx_lm
            reference += f" and MLX-LM {mlx_lm.__version__} packed GDN recurrence"
            inner = max(2, min(inner, 8192 // (rows * len(layers))))
        result = bench._paired_abba(
            name, shape, f"compiled MetalInfer {args.case}", reference,
            fast, stock, gate, blocks=40, inner=inner,
        )
        result.update(
            schema="metalinfer-qwen4.v1", checkpoint_sha256=tensors.digests,
            layers=layers, seed=seed, scope=f"One sweep of {scope}. The same synthetic input is used at each layer.",
        )
        return result

    return measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    cli.add_argument("--case", choices=(*_CASES, *_VOCAB), required=True)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--layer", type=int)
    group.add_argument("--all-layers", action="store_true")
    cli.add_argument("--rows", type=int, default=1)
    cli.add_argument("--top-k", type=int, default=512, help="Number of four-token blocks for mask cases")
    args = cli.parse_args()
    if args.rows < 1:
        cli.error("--rows must be positive")
    checkpoint_bench.run(args, __file__, _prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded hybrid run · {exc}") from exc
