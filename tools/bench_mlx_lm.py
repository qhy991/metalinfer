#!/usr/bin/env python3
"""Paired checks on local MLX-LM weights. No downloads. Raw text requests use the local tokenizer.json."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import mlx_lm
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import ArraysCache, make_prompt_cache
from mlx_lm.models.gated_delta import gated_delta_kernel

from metalinfer import _measurement as measurement, _sampling as sampling, bench, device, ops
from metalinfer._local import _load, _local_config
import checkpoint_bench
from metalinfer.mlx_lm import (PromptPrefix, _FusedGDN, _output_weight, _projection_inputs, inspect_local, inspect_model,
                               make_sampler, optimize, packed_nbytes, unavailable_reason)


_PREPARE = ("pack_prepare", "shared_prepare")
_PACKED = ("packed", "packed_stock", "packed_once", "shared_warm", "shared_once")
_OPTIMIZED = ("sampled_optimized", "nucleus_optimized")
_BOUNDED = ("sampled", "sampled_optimized")
_REQUESTS = ("generate", "gates_request", "sampled", "nucleus_request", "prefix", *_OPTIMIZED, *_PACKED)
_HEADS = ("head", "head_step", "head_sweep")
_SAMPLING = {"sample": ("fused", "full"), "mass": ("parallel", "fused"), "nucleus": ("radix", "full")}


_BACKBONES = {
    "d3": ("d3_text", "D3-Lite text backbone without the readout or vision modules"),
    "minicpm-ocr": ("minicpm_ocr_text", "MiniCPM-OCR text backbone without image encoding or the merger"),
    "qwen3-asr": ("qwen3_asr_text", "Qwen3-ASR text backbone without audio encoding"),
}


def _fingerprint(path):
    weights = sorted(path.glob("model*.safetensors"))
    if not weights:
        raise ValueError("expected a local checkpoint containing model*.safetensors")
    digests = {}
    for file in [path / "config.json", *weights]:
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        digests[file.name] = digest.hexdigest()
    return digests


def _equal(candidate, baseline):
    a = tree_flatten(candidate)
    b = tree_flatten(baseline)
    if len(a) != len(b):
        raise ValueError("different output structures")
    checks = []
    for (key, x), (other, y) in zip(a, b):
        if key != other or type(x) is not type(y):
            raise ValueError(f"different structure at {key}")
        if isinstance(x, mx.array):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"different shape or dtype at {key}")
            checks.append(mx.array_equal(x, y))
        elif x != y:
            raise ValueError(f"different metadata at {key}")
    if not checks or not mx.all(mx.stack(checks)).item():
        raise ValueError("model outputs or cache tensors differ")


def _nucleus_case(model, prompt):
    # Preserve MLX-LM's log-probability dtype and normalization.
    logits = model(prompt[None], cache=make_prompt_cache(model))[:, -1, :]
    x = logits - mx.logsumexp(logits, keepdims=True)
    if x.dtype != mx.bfloat16 or not 1 < x.shape[-1] <= 262144:
        raise ValueError("nucleus expects a BF16 log-probability row with 2..262144 tokens")
    mx.eval(x)

    def sample(mode, seed=42):
        return ops.sample_topkp_gpu(x, seed, prompt.size, top_p=0.95, selection=mode)

    def gate():
        fp32 = mx.where(mx.isfinite(x), x.astype(mx.float32), -mx.inf)
        order = sampling._radix_order(x)
        _equal(order, mx.argsort(-fp32, axis=-1))
        params = mx.array([1.0, 0.95])
        _equal(sampling._topkp_stats(x, params), sampling._topkp_stats(fp32, params))
        for seed in range(32, 64):
            _equal(sample("radix", seed), sample("full", seed))
        return "All sorted IDs, FP32 maximum and mass, and 32 seeded tokens match the full-sort GPU sampler"

    return (partial(sample, "radix"), partial(sample, "full"), gate,
            "MetalInfer uncapped top-p sampling on one precomputed BF16 log-probability row, "
            "including dispatch, temporary allocations and mx.eval. Excludes the forward pass, "
            "normalization and token readback.", False)


def _sampling_case(model, prompt, case):
    if case == "nucleus":
        return _nucleus_case(model, prompt)
    length = prompt.size
    logits = model(prompt[None], cache=make_prompt_cache(model))[0, -1].astype(mx.float32)
    mx.eval(logits)
    if (not sampling._can_merge_topk(logits.size, 20)
            or (case == "mass" and logits.size > 262144)):
        raise ValueError("the vocabulary does not fit the fused selector")

    def sample(mode, seed=42):
        return ops.sample_topkp_gpu(logits, seed, length, 0.6, 20, 0.95, selection=mode)

    def gate():
        _equal(sampling._merged_topk(logits[None], 20).astype(mx.uint32), mx.argsort(-logits)[None, :20])
        for seed in range(32, 64):
            ref = ops.sample_topkp(logits, seed, length, 0.6, 20, 0.95)[0]
            if any(sample(mode, seed).item() != ref for mode in ("full", "fused", "parallel", "auto")):
                raise ValueError(f"sampling mismatch at seed {seed}")
        return "Stable top 20 and all 32 seeded IDs agree with full sort and host sampling"

    candidate, baseline = _SAMPLING[case]
    return (partial(sample, candidate), partial(sample, baseline), gate,
            "MetalInfer sampling on one precomputed final FP32 logit vector, "
            "including dispatch, temporary allocations and mx.eval. Excludes model "
            "inference, the cast and token readback.", False)


def _qk_case(model, prompt):
    length = prompt.size
    layer = next((l for l in model.layers if hasattr(l, "self_attn")), None)
    if layer is None or not hasattr(layer.self_attn, "q_norm"):
        raise ValueError("QK requires separate Q/K norms and half-split RoPE")
    attn = layer.self_attn
    x = layer.input_layernorm(model.model.embed_tokens(prompt[None]))
    dim, rot = attn.q_norm.weight.size, attn.rope.dims
    q = attn.q_proj(x)
    if hasattr(attn, "num_attention_heads"):
        q = q.reshape(1, length, attn.num_attention_heads, -1)[..., :dim]
    else:
        q = q.reshape(1, length, attn.n_heads, dim)
    k = attn.k_proj(x).reshape(1, length, -1, dim)
    pos = 32
    basis = mx.concatenate([mx.ones(rot // 2), mx.zeros(rot // 2)])
    table = attn.rope(mx.broadcast_to(basis, (1, 1, length, rot)), offset=pos)[0, 0]
    mx.eval(q, k, table)

    def fused():
        return ops.split_qk_norm_rope(q, k, attn.q_norm.weight, attn.k_norm.weight,
                                     table, eps=attn.q_norm.eps)

    def stock():
        return (attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=pos),
                attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=pos))

    def gate():
        _equal(fused(), stock())
        return "Normalized rotated Q and K match exactly"

    return (fused, stock, gate,
            f"First attention module with Q/K head counts {q.shape[2]}/{k.shape[2]}, "
            f"head width {dim} and rotary width {rot}, starting position {pos}. "
            "Includes dispatch, allocations and mx.eval. Excludes the reusable FP32 table, "
            "embedding, input normalization and projections.", False)


def _projection_case(model, prompt):
    length = prompt.size
    if not hasattr(model.layers[0], "linear_attn") or length != 1:
        raise ValueError("projections requires GDN and --prompt 1")
    layers = [l for l in model.layers if hasattr(l, "linear_attn")]
    embedding = model.model.embed_tokens(prompt[None])
    xs = [l.input_layernorm(embedding) for l in layers]
    modules = [l.linear_attn for l in layers]
    if any(type(g.in_proj_qkv) is not nn.Linear for g in modules):
        raise ValueError("projections requires BF16 matrices, use gdn_gates for affine Q4")
    weights = [(g.in_proj_qkv.weight, g.in_proj_z.weight, g.in_proj_a.weight, g.in_proj_b.weight)
               for g in modules]
    mx.eval(xs, weights)

    def stock():
        return [(g.in_proj_qkv(x), g.in_proj_z(x).reshape(1, 1, -1, 128),
                 g.in_proj_a(x), g.in_proj_b(x)) for x, g in zip(xs, modules)]

    def fused():
        return [ops.gdn_input_gemv(x, *w) for x, w in zip(xs, weights)]

    def gate():
        _equal(fused(), stock())
        return f"All four projection tensors equal in {len(xs)} layers"

    return (fused, stock, gate,
            f"One sweep through {len(xs)} different GDN projection sets, each with its "
            "own normalized copy of the same embedding. Includes allocations, dispatch "
            "and mx.eval. Excludes normalization and recurrence.", False)


def _prefill_case(model, view, prompt):
    def prefill(m):
        cache = make_prompt_cache(m)
        logits = m(prompt[None], cache=cache)
        return logits, [entry.state for entry in cache]

    def gate():
        _equal(prefill(view), prefill(model))
        return "All prompt logits and all cache tensors equal"

    # Same lazy boundary as the prompt chunks in generate_step. Evaluating
    # only the caches avoids timing the unused all-token vocabulary logits.
    return (lambda: prefill(view)[1], lambda: prefill(model)[1], gate,
            "One fresh prompt cache, model dispatch and mx.eval of all cache states. "
            "Excludes the unused final logits and cache clearing.", False)


def _mlp_case(model, view, prompt, *, sweep):
    count = len(model.layers) if sweep else 1
    layers = [(model.layers[i], view.layers[i]) for i in range(count)]
    if prompt.size != 1 or any(a.mlp is b.mlp for a, b in layers):
        raise ValueError("MLP requires qualified dense layers and --prompt 1")
    embedding = model.model.embed_tokens(prompt[None])
    xs = [layer.post_attention_layernorm(embedding) for layer, _ in layers]
    mx.eval(xs)

    def run(which):
        if not sweep:
            return layers[0][which].mlp(xs[0])
        return [pair[which].mlp(x) for x, pair in zip(xs, layers)]

    def gate():
        _equal(run(1), run(0))
        return f"Dense feed-forward outputs equal for {count} layer(s)"

    scope = f"One independent sweep of {count} MLPs" if sweep else "Layer 0"
    return (partial(run, 1), partial(run, 0), gate,
            f"{scope} including gate, up and down projections, SwiGLU, dispatch, allocations and mx.eval. "
            "Excludes embedding and per-layer input normalization.", False)


def _gdn_output_case(model, prompt):
    first = model.layers[0]
    if not hasattr(first, "linear_attn"):
        raise ValueError("the first layer has no GDN")
    layer = first.linear_attn
    heads = layer.num_v_heads
    x = first.input_layernorm(model.model.embed_tokens(prompt[None]))
    history = mx.zeros((1, 3, layer.conv_dim), mx.bfloat16)
    state = mx.zeros((1, heads, 128, 128), mx.float32)
    *params, _ = ops.gdn_prefill_inputs(
        layer.in_proj_qkv(x), layer.in_proj_a(x), layer.in_proj_b(x), history,
        layer.conv1d.weight, layer.A_log, layer.dt_bias,
    )
    y, _ = gated_delta_kernel(*params, state)
    z = layer.in_proj_z(x).reshape(y.shape)
    mx.eval(y, z)

    def candidate():
        return ops.gdn_output(y, z, layer.norm.weight, eps=layer.norm.eps)

    def gate():
        _equal(candidate(), layer.norm(y, z))
        return "All gated head outputs equal MLX-LM"

    return (candidate, partial(layer.norm, y, z), gate,
            "Layer 0 RMSNorm and SiLU output gate on precomputed recurrence and gate tensors. "
            "Includes dispatch, allocation and mx.eval. Excludes the output projection.", False)


def _gdn_gates_case(model, prompt):
    layers = [l for l in model.layers if hasattr(l, "linear_attn")]
    if not layers or prompt.size != 1:
        raise ValueError("gdn_gates requires GDN and --prompt 1")
    embedding = model.model.embed_tokens(prompt[None])
    prefix = model.model.embed_tokens(mx.arange(32)[None])
    groups = []

    def weight(p):
        if type(p) is nn.Linear and "bias" not in p:
            return p.weight
        if (type(p) is nn.QuantizedLinear and "bias" not in p
                and (p.mode, p.bits, p.group_size) == ("affine", 4, 64)):
            return p.weight, p.scales, p.biases
        raise ValueError("unsupported gate weights")

    for layer in layers:
        g = layer.linear_attn
        cache = ArraysCache(2)
        g(layer.input_layernorm(prefix), cache=cache)
        x = layer.input_layernorm(embedding)
        qkv, z = g.in_proj_qkv(x), g.in_proj_z(x).reshape(1, 1, -1, 128)
        state = (cache[0], g.conv1d.weight, cache[1], g.A_log, g.dt_bias, g.norm.weight)
        a, b = weight(g.in_proj_a), weight(g.in_proj_b)
        mx.eval(x, qkv, z, a, b, state)
        groups.append((g, x, qkv, z, a, b, state))

    def run(inline):
        outputs = []
        for g, x, qkv, z, a, b, state in groups:
            if not inline:
                a, b = g.in_proj_a(x), g.in_proj_b(x)
            outputs.append(ops.gdn_decode_step(qkv, z, a, b, *state, eps=g.norm.eps,
                                               gate_input=x if inline else None))
        return outputs

    def gate():
        _equal(run(True), run(False))
        return f"All {len(layers)} outputs, convolution histories and FP32 states equal"

    return (partial(run, True), partial(run, False), gate,
            f"{len(layers)} independent GDN layers from precomputed QKV and Z and 32-token histories. "
            "Includes A/B projections and the decode step. Excludes the final projection.", False)


def _gdn_case(model, view, prompt):
    if not hasattr(model.layers[0], "linear_attn"):
        raise ValueError("the first layer has no GDN")
    stock = model.layers[0].linear_attn
    fast = view.layers[0].linear_attn
    if stock is fast:
        raise ValueError("first GDN layer is unchanged")
    proj = model.layers[0].input_layernorm
    embed = model.model.embed_tokens
    x = proj(embed(prompt[None]))
    initial = ArraysCache(2)
    stock(proj(embed(mx.arange(32)[None])), cache=initial)
    mx.eval(x, initial.state)

    def layer(op):
        cache = ArraysCache(2)
        cache[0], cache[1] = initial[0], initial[1]
        y = op(x, cache=cache)
        return y, cache[0], cache[1]

    def gate():
        _equal(layer(fast), layer(stock))
        return "GDN output, convolution history and FP32 state equal"

    return (lambda: layer(fast), lambda: layer(stock), gate,
            "Layer 0 GDN, from its input projections through its output projection. "
            "Includes dispatch, cache wrapper, allocations and mx.eval of output and caches. "
            "Excludes embedding, input RMSNorm and preparation of the initial 32-ID cache.", False)


def _mpp_case(model, prompt):
    from mlx_lm.models.activations import swiglu

    mlp = model.layers[0].mlp
    x = model.layers[0].post_attention_layernorm(model.model.embed_tokens(prompt[None]))
    gate_weight = mlp.gate_proj.weight
    up_weight = mlp.up_proj.weight
    if not device.is_g17d_mlx(mx.__version__):
        raise ValueError("MPP benchmark requires the qualified MLX and Metal 4 device")
    mx.eval(x)

    def fused():
        return ops.mpp_swiglu_gemm(gate_weight, up_weight, x)

    def stock():
        return swiglu(mlp.gate_proj(x), mlp.up_proj(x))

    def gate():
        _equal(fused(), stock())
        return "BF16 gate/up projections with SwiGLU match stock MLX-LM exactly"

    return (fused, stock, gate,
            f"Layer 0 paired projections of shape {gate_weight.shape} with SwiGLU. "
            "Includes dispatch, allocation and mx.eval. Excludes the down projection, "
            "embedding and input normalization.", False)


def _head_case(model, prompt, case, group_columns):
    weight = _output_weight(model)
    head = ops.GreedyHead(weight, implementation="screen", group_columns=group_columns)
    metadata = dict(head_nbytes=head.nbytes, head_bits=head.bits, grouped_columns=head.grouped,
                    vocab=weight.shape[0], hidden_size=weight.shape[1])
    if case == "head_step":
        if prompt.size < 2:
            raise ValueError("head_step needs a prefix and one remaining prompt ID")
        prefix = PromptPrefix(model, prompt[:-1])
        last = prompt[None, -1:]
        mx.eval(last)

        def run(screen, keep=False):
            cache = prefix.fork()
            ids = (head(model.model(last, cache=cache)) if screen
                   else mx.argmax(model(last, cache=cache), axis=-1))
            return (ids, [entry.state for entry in cache]) if keep else ids

        def gate():
            _equal(run(True, True), run(False, True))
            return "Greedy token and all post-step cache tensors match"

        candidate, baseline = partial(run, True), partial(run, False)
        scope = (f"One incremental forward on the same inference view, including a fork of a "
                 f"{prefix.length}-token cache, output projection and device argmax. "
                 "Excludes prefix creation and token readback.")
    elif case == "head_sweep":
        if prompt.size < 8:
            raise ValueError("head_sweep needs at least eight prompt IDs")
        hidden = model.model(prompt[None], cache=make_prompt_cache(model))
        positions = [i * (prompt.size - 1) // 7 for i in range(8)]
        metadata.update(positions=positions)
        inputs = [hidden[:, i:i + 1] for i in positions]
        mx.eval(inputs)

        def candidate():
            return [head(row) for row in inputs]

        def baseline():
            return [mx.argmax(row @ weight.T, axis=-1) for row in inputs]

        def gate():
            _equal(candidate(), baseline())
            return f"All selected IDs match full BF16 projection at positions {positions}"

        scope = ("One sweep of eight independent single-vector projections with device argmax on "
                 "precomputed hidden rows. Excludes text-model evaluation and token readback.")
    else:
        hidden = model.model(prompt[None], cache=make_prompt_cache(model))
        x = hidden[:, -1:]
        mx.eval(hidden, x)

        def baseline():
            return mx.argmax(x @ weight.T, axis=-1)

        def gate():
            indices = sorted({0, prompt.size // 2, prompt.size - 1})
            for i in indices:
                row = hidden[:, i:i+1]
                _equal(head(row), mx.argmax(row @ weight.T, axis=-1))
            return f"Selected IDs match full BF16 projection at prompt positions {indices}"

        candidate = partial(head, x)
        scope = ("Output projection and device argmax on the last precomputed hidden row. "
                 "Excludes text-model evaluation and token readback.")
    return (candidate, baseline, gate,
            f"{scope} Includes dispatch, temporary allocations and mx.eval. "
            f"Excludes one-time preparation of {head.nbytes} extra bytes.", False), metadata


def _logits_case(model, prompt):
    weight = _output_weight(model)
    hidden = model.model(prompt[None], cache=make_prompt_cache(model))
    x = hidden[:, -1:]
    mx.eval(hidden, x, weight)
    packed, metadata = checkpoint_bench.prepare_packed(
        lambda: ops.LosslessBF16(weight), lambda projection: projection.nbytes,
    )
    metadata.update(vocab=weight.shape[0], hidden_size=weight.shape[1])

    def gate():
        indices = sorted({0, prompt.size // 2, prompt.size - 1})
        for i in indices:
            row = hidden[:, i:i+1]
            _equal(packed(row), row @ weight.T)
        return f"All BF16 logits match the raw projection at prompt positions {indices}"

    return (partial(packed, x), lambda: x @ weight.T, gate,
            "Full BF16 logits from one precomputed hidden row, including dispatch and mx.eval.",
            False), metadata


def _pack_case(model, *, shared=False):
    plan = inspect_model(model, pack=True)
    if not plan.pack:
        raise ValueError("no qualified lossless model view for this configuration")
    text = getattr(model, "language_model", model)
    weights = list(_projection_inputs(text, plan.gdn_layers, plan.swiglu_layers).values())
    mx.eval(weights)

    def prepare():
        return ops.LosslessBF16.prepare_many(weights, share_weights=shared)

    def reference():
        if shared:
            return ops.LosslessBF16.prepare_many(weights)
        return [ops.LosslessBF16(*w) if isinstance(w, tuple) else ops.LosslessBF16(w) for w in weights]

    def size(projections):
        return sum(p.nbytes for p in projections)

    batch, metadata = checkpoint_bench.prepare_packed(prepare, size)
    del batch
    sequence, control = checkpoint_bench.prepare_packed(reference, size)
    del sequence
    metadata["projections"] = len(weights)
    if shared:
        metadata.update(compact_nbytes=control["packed_nbytes"], compact_peak_nbytes=control["pack_peak_nbytes"])
    else:
        if control["packed_nbytes"] != metadata["packed_nbytes"]:
            raise ValueError("different retained bytes after batch preparation")
        metadata["sequential_peak_nbytes"] = control["pack_peak_nbytes"]

    def gate():
        mx.random.seed(41)
        for a, b in zip(prepare(), reference(), strict=True):
            x = mx.random.normal((1, 1, a.k)).astype(mx.bfloat16)
            if a.share_weights != shared or b.share_weights or (not shared and a.nbytes != b.nbytes):
                raise ValueError("unexpected projection storage")
            if not mx.array_equal(a(x), b(x)).item():
                raise ValueError("BF16 projections differ")
        return f"BF16 outputs match for {len(weights)} projections, input seed 41"

    boundary = (f"One preparation of all {len(weights)} projections from loaded weights, including "
                f"allocation and synchronization. Candidate retains {metadata['packed_nbytes']} additional "
                f"bytes, baseline {control['packed_nbytes']}. Peak active MLX memory increased by "
                f"{metadata['pack_peak_nbytes']} and {control['pack_peak_nbytes']} bytes respectively. "
                "Excludes original weights and model evaluation.")
    return (prepare, reference, gate, boundary, True), metadata


def _request_case(reference, view, prompt, tokens, sampled, prefix=None, *, pack_once=False,
                  nucleus=False, selection="auto", top_k=20, top_p=0.95, text=None, phases=None):
    stream = mx.default_stream(mx.gpu)
    verified = []

    def generate(m, selection, keep=False, reuse=None, arm="baseline"):
        if text is not None:
            tokenizer, raw = text
            start = perf_counter_ns()
            inputs = mx.array(tokenizer.encode(raw, add_special_tokens=False).ids)
        else:
            inputs = prompt
        sampler = None
        if sampled:
            sampler = make_sampler(seed=42, base_pos=prompt.size, temperature=1.0 if nucleus else 0.6,
                                   top_k=None if nucleus else top_k, top_p=top_p, selection=selection)
        cache = make_prompt_cache(m) if reuse is None else reuse.fork()
        remaining = inputs if reuse is None else inputs[reuse.length:]
        iterator = generate_step(remaining, m, max_tokens=tokens, sampler=sampler,
                                 stream=stream, prompt_cache=cache)
        if text is None:
            rows = list(iterator)
        else:
            iterator = iter(iterator)
            first = next(iterator, None)
            if first is None:
                raise ValueError("generation stopped before the first token")
            first_id = perf_counter_ns()
            rows = [first, *iterator]
            last_id = perf_counter_ns()
        mx.synchronize(stream)
        ids = [token for token, _ in rows]
        output = None
        if text is not None:
            output = tokenizer.decode(ids, skip_special_tokens=False)
            if phases and not keep:
                phases["first_id_us"][arm].append((first_id - start) / 1000)
                phases["emission_us"][arm].append((last_id - first_id) / 1000)
        if len(ids) != tokens or (verified and ids != verified):
            raise ValueError("generated IDs differ or generation stopped early")
        if keep:
            return ids, [scores for _, scores in rows], [entry.state for entry in cache], output
        return ids

    mode = "sampled" if sampled else "greedy"

    def candidate(keep=False):
        target = optimize(view, pack=pack_once) if pack_once else view
        return generate(target, selection, keep=keep, reuse=prefix, arm="candidate")

    def gate():
        baseline = generate(reference, "full", keep=True)
        # A preflight and the timing harness can both invoke the gate.
        # Retain the first reference IDs for every subsequent call.
        if not verified:
            verified.extend(baseline[0])
        if nucleus and any(row.dtype != mx.bfloat16 for row in baseline[1]):
            raise ValueError("nucleus request expects BF16 log probabilities")
        _equal(candidate(keep=True), baseline)
        if phases is not None:
            for metric in ("first_id_us", "emission_us"):
                phases[metric] = {"baseline": [], "candidate": []}
        parity = f"All {tokens} {mode} IDs, per-step log probabilities and final cache tensors equal"
        return parity + (" with identical decoded text" if text else "")

    setup = ("fresh cache and prompt processing" if prefix is None else
             f"fork and suffix processing versus fresh prefill of all IDs, excluding preparation "
             f"of the {prefix.length}-ID prefix ({prefix.nbytes} cache bytes)")
    io = ("Includes raw text encoding and final text decoding without special-token filtering. No EOS stop."
          if text else "No tokenization, detokenization or EOS stop.")
    return (candidate, partial(generate, reference, "full"), gate,
            f"One complete MLX-LM generate_step iterator, {setup}, "
            f"{tokens} {mode} IDs, MLX-LM lookahead, stream synchronization and ID check. {io}", True)


def _extend_case(view, prompt, prefix):
    suffix = prompt[prefix.length:]
    mx.eval(suffix)
    # The same boundary must separate the parent and suffix in both arms.
    step = prefix.length

    def extend():
        return prefix.extend(suffix, prefill_step_size=step)

    def rebuild():
        return PromptPrefix(view, prompt, prefill_step_size=step)

    def gate():
        branch, fresh = extend(), rebuild()
        if branch.length != fresh.length or branch.nbytes != fresh.nbytes:
            raise ValueError("extended prefix length or storage differs")
        a, b = branch.fork(), fresh.fork()
        _equal([c.state for c in a], [c.state for c in b])
        _equal(view(prompt[None, -1:], cache=a), view(prompt[None, -1:], cache=b))
        return "All snapshot cache states, byte counts and next-token logits match"

    return (extend, rebuild, gate,
            f"One in-memory prefix snapshot with chunk size {step}, including cache materialization. "
            "Excludes preparation of the shared parent and subsequent decoding.", True)


def _cases(model, view, prompt, case, tokens, prefix=None, *, top_k=20, top_p=0.95, text=None, phases=None):
    if case == "prefix_extend":
        return _extend_case(view, prompt, prefix)
    if case in _SAMPLING:
        return _sampling_case(model, prompt, case)
    if case in _REQUESTS:
        # Isolate sampling or prefix reuse on the same view.
        if case == "nucleus_request":
            return _request_case(view, view, prompt, tokens, sampled=True, nucleus=True, selection="radix")
        ref = view if case in ("sampled", "prefix") else model
        return _request_case(ref, view, prompt, tokens, sampled=case == "sampled", prefix=prefix,
                             top_k=top_k, top_p=top_p, text=text, phases=phases)
    if case == "mpp":
        return _mpp_case(model, prompt)
    if case == "qk":
        return _qk_case(model, prompt)
    if case == "projections":
        return _projection_case(model, prompt)
    if case == "gdn_output":
        return _gdn_output_case(model, prompt)
    if case == "gdn_gates":
        return _gdn_gates_case(model, prompt)
    if case in ("mlp", "mlp_sweep"):
        return _mlp_case(model, view, prompt, sweep=case == "mlp_sweep")
    return {"prefill": _prefill_case, "gdn": _gdn_case}[case](model, view, prompt)


def _measure(args, model, view, prompt, files, prefix=None, *, text=None):
    metadata = {}
    phases = {} if text else None
    nucleus = args.case in ("nucleus", "nucleus_request", "nucleus_optimized")
    if args.case in _PREPARE:
        case, metadata = _pack_case(model, shared=args.case == "shared_prepare")
    elif args.case == "gates_request":
        # Change only the inline gates on the private measurement view.
        reference = optimize(model)
        count = 0
        for layer in view.layers:
            gdn = getattr(layer, "linear_attn", None)
            if isinstance(gdn, _FusedGDN):
                layer.linear_attn = _FusedGDN(gdn, inline_gates=True)
                count += int(layer.linear_attn._mi_gate_weights is not None)
        if not count:
            raise ValueError("no eligible GDN gate projections")
        metadata["inline_gate_layers"] = count
        case = _request_case(reference, view, prompt, args.tokens, sampled=False)
    elif args.case in _OPTIMIZED:
        pack = inspect_model(model, pack=True).pack
        if pack:
            mx.eval(model.parameters())
            view, metadata = checkpoint_bench.prepare_packed(lambda: optimize(model, pack=True), packed_nbytes)
        if args.prefix_length is not None:
            prefix = PromptPrefix(view, prompt[:args.prefix_length])
        metadata.update(pack=pack, reuse_prefix=prefix is not None)
        case = _request_case(model, view, prompt, args.tokens, sampled=True, prefix=prefix, nucleus=nucleus,
                             top_k=args.top_k, top_p=args.top_p, text=text, phases=phases)
    elif args.case in _PACKED:
        if not inspect_model(model, pack=True).pack:
            raise ValueError("no qualified lossless model view for this configuration")
        mx.eval(model.parameters())
        mode = "shared" if args.case in ("shared_warm", "shared_once") else True
        packed, metadata = checkpoint_bench.prepare_packed(lambda: optimize(model, pack=mode), packed_nbytes)
        reference = view if args.case == "packed" else model
        if args.case == "shared_warm":
            reference, control = checkpoint_bench.prepare_packed(lambda: optimize(model, pack=True), packed_nbytes)
            metadata.update(compact_nbytes=control["packed_nbytes"], compact_peak_nbytes=control["pack_peak_nbytes"])
        once = args.case in ("packed_once", "shared_once")
        case = _request_case(reference, model if once else packed, prompt, args.tokens,
                             sampled=False, pack_once=mode if once else False)
        del packed
    elif args.case == "packed_logits":
        case, metadata = _logits_case(model, prompt)
    elif args.case in _HEADS:
        case, metadata = _head_case(view, prompt, args.case, args.group_columns)
    else:
        case = _cases(model, view, prompt, args.case, args.tokens, prefix,
                      top_k=args.top_k, top_p=args.top_p, text=text, phases=phases)
    fn, stock, gate, boundary, host = case
    name = f"{args.label}_{args.case}_p{args.prompt}"
    if args.case in _REQUESTS:
        name += f"_n{args.tokens}"
    if args.only:
        name += "_" + args.only + "_only"
    inner = 1
    if args.case in ("gdn", "mlp", "qk"):
        inner = 6 if args.prompt > 1 else (128 if args.case == "mlp" else 32)
    shape = f"B=1, L={args.prompt}, {args.precision}"
    if text:
        import tokenizers
        digest = hashlib.sha256(text[1].encode("utf-8")).hexdigest()
        metadata.update(prompt_sha256=digest, tokenizers_version=tokenizers.__version__, phases=phases)
        shape += f", raw text, tokenizers {tokenizers.__version__}, no chat template or added special tokens"
        name += "_text" + digest[:12]
    else:
        shape += ", synthetic token IDs arange(L)"
    if nucleus:
        vocab = model.model.embed_tokens.weight.shape[0]
        metadata.update(seed=42, temperature=1.0, top_k=None, top_p=0.95, base_pos=prompt.size,
                        vocab=vocab, logprob_dtype="bfloat16")
        shape += f", V={vocab}, BF16 log probabilities, uncapped p=0.95, T=1, seed 42"
    elif args.case in _BOUNDED:
        vocab = model.model.embed_tokens.weight.shape[0]
        metadata.update(seed=42, temperature=0.6, top_k=args.top_k, top_p=args.top_p,
                        base_pos=prompt.size, vocab=vocab, sampler_dtype="float32")
        shape += f", V={vocab}, FP32 sampler input, k={args.top_k}, p={args.top_p}, T=0.6, seed 42"
        if (args.top_k, args.top_p) != (20, 0.95):
            name += f"_k{args.top_k}_p{round(args.top_p * 100)}"
    if args.projection_format:
        metadata.update(projection_format=args.projection_format)
    engine = "stock MLX-LM" if model is view else "MLX-LM inference view"
    candidate, baseline = "MLX-LM with MetalInfer operators", "stock MLX-LM"
    if args.case == "gates_request":
        candidate = "MetalInfer view with inline GDN gate projections"
        baseline = "same MetalInfer view with separate MLX GDN gate projections"
    if args.case in _PREPARE:
        name = f"{args.label}_{args.case}"
        shape = f"{metadata['projections']} separate BF16 projections, including SwiGLU pairs"
        if args.case == "shared_prepare":
            candidate = "LosslessBF16.prepare_many with shared source matrices"
            baseline = "LosslessBF16.prepare_many with independent raw groups"
        else:
            candidate, baseline = "LosslessBF16.prepare_many", "individual LosslessBF16 constructors"
        inner = 2
    elif args.case in _OPTIMIZED:
        baseline = "stock MLX-LM with MetalInfer full-sort sampling"
        candidate = "MLX-LM inference view with MetalInfer auto sampling"
        if metadata["pack"]:
            candidate += " and lossless BF16 projections"
            boundary += (f" Excludes preparing {metadata['packed_nbytes']} extra packed bytes "
                         f"with peak active MLX memory increase of {metadata['pack_peak_nbytes']} bytes.")
        if prefix is not None:
            name += f"_shared{prefix.length}"
            shape += f", shared prefix={prefix.length}, suffix={prompt.size-prefix.length}"
            candidate += " with a forked prefix"
    elif "packed_nbytes" in metadata:
        packing = "Includes creating the view and" if args.case in ("packed_once", "shared_once") else "Excludes"
        boundary += (f" {packing} packing {metadata['packed_nbytes']} extra bytes "
                     f"with peak active MLX memory increase of {metadata['pack_peak_nbytes']} bytes.")
        if args.case == "packed_logits":
            shape += f", V={metadata['vocab']}, H={metadata['hidden_size']}"
            candidate, baseline = "LosslessBF16", "MLX BF16 matvec"
            inner = 32
        else:
            candidate = "MLX-LM inference view with lossless BF16 projections"
            if args.case == "packed":
                baseline = "MLX-LM inference view without packing"
            if args.case in ("shared_once", "shared_warm"):
                candidate += " and shared source matrices"
            if args.case == "shared_warm":
                baseline = "same inference view with independent raw groups"
                boundary += (f" Excludes preparing {metadata['compact_nbytes']} extra bytes for the control "
                             f"with peak active MLX memory increase of {metadata['compact_peak_nbytes']} bytes.")
            if args.case in ("packed_once", "shared_once"):
                candidate += " prepared on each request"
    elif args.case in _HEADS:
        candidate = f"{metadata['head_bits']}-bit screening and exact BF16 winner"
        if metadata["grouped_columns"]:
            name += "_grouped"
            candidate += " with screening columns grouped by standard deviation"
        baseline = "full BF16 projection and MLX argmax"
        shape += f", V={metadata['vocab']}, H={metadata['hidden_size']}"
        inner = 32 if args.case == "head" else 4
    elif args.case in _SAMPLING:
        candidate, baseline = ("sample_topkp_gpu " + mode for mode in _SAMPLING[args.case])
        if not nucleus:
            shape += f", V={model.model.embed_tokens.weight.shape[0]}, F32 logits, k=20, p=0.95, T=0.6, seed 42"
        inner = 32 if nucleus else 8
    elif prefix is not None:
        name += f"_shared{prefix.length}"
        shape += f", shared prefix={prefix.length}, suffix={prompt.size-prefix.length}"
        if args.case == "prefix_extend":
            candidate = f"extend the prepared prompt prefix on {engine}"
            baseline = f"rebuild the longer prefix on the same {engine}"
            inner = 3
        else:
            candidate = f"{engine}, forked MetalInfer prefix"
            baseline = f"same {engine}, fresh prompt cache"
            shape += ", greedy"
    elif args.case == "nucleus_request":
        candidate = "MLX-LM inference view, MetalInfer radix sampling"
        baseline = "same MLX-LM inference view, MetalInfer full-sort sampling"
    elif args.case == "sampled":
        candidate = f"{engine}, MetalInfer auto sampling"
        baseline = f"same {engine}, MetalInfer full-sort sampling"
    elif args.case == "mlp_sweep":
        inner = 4
        shape += f", {len(model.layers)} independent MLPs"
    elif args.case == "mpp":
        candidate, baseline = "mpp_swiglu_gemm", "MLX-LM separate projections and SwiGLU"
        inner = 4
    elif args.case == "qk":
        candidate, baseline = "split_qk_norm_rope", "MLX-LM separate Q/K RMSNorm and RoPE"
    elif args.case == "projections":
        inner = 4
        candidate, baseline = "gdn_input_gemv", "MLX-LM separate projections"
    elif args.case == "gdn_output":
        inner = max(4, min(64, 16384 // args.prompt))
        candidate, baseline = "gdn_output", "MLX-LM RMSNormGated"
    elif args.case == "gdn_gates":
        inner = 8
        candidate, baseline = "gdn_decode_step with inline gate projections", "MLX A/B projections and gdn_decode_step"
    warmup = 6
    if args.weight_id:
        manifest = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        name += "_w" + hashlib.sha256(manifest).hexdigest()[:12]
    result = bench._paired_abba(
        name, shape, candidate, baseline, fn, stock, gate,
        blocks=40, inner=inner, warmup=warmup, host_results=host,
    )
    result.update(
        boundary=(f"Warm host wall time per call. {boundary} "
                  f"{inner} call(s) per sample. Loading, compilation and {warmup} warmups excluded."),
        **metadata, mlx_lm_version=mlx_lm.__version__, schema="metalinfer-mlx-lm.v1", checkpoint_sha256=files,
        prompt_length=0 if args.case in _PREPARE else args.prompt, model_type=model.model_type,
        generated_ids=args.tokens if args.case in _REQUESTS else 0,
        scope=f"MLX-LM `{mlx_lm.__version__}` runs {args.scope}.",
        case=args.case, operators=args.only or (args.case if args.case != "generate" else "all"),
    )
    if prefix is not None:
        result.update(prefix_length=prefix.length, prefix_nbytes=prefix.nbytes)
    if text:
        measurement.check_request_phases(result)
    return result


def _prepare(args):
    standalone = args.case in (*_SAMPLING, "head", "head_sweep", "packed_logits",
                               "projections", "gdn_output", "gdn_gates", "qk", "mpp")
    require_view = args.case not in ("sampled", "prefix", "prefix_extend")
    if not standalone:
        reason = unavailable_reason(require_view=require_view)
        if reason:
            raise ValueError(reason)
    files = _fingerprint(args.model)
    cfg, args.text_backbone = _local_config(args.model, args.text_backbone)
    model = _load(args.model, args.text_backbone, cfg)
    args.label, args.scope = _BACKBONES.get(args.text_backbone, (model.model_type, "text inference"))
    args.precision, args.projection_format = "BF16", None
    first = getattr(model.layers[0], "linear_attn", None)
    proj = getattr(first, "in_proj_qkv", None)
    if type(proj) is nn.QuantizedLinear:
        args.projection_format = dict(bits=proj.bits, group_size=proj.group_size, mode=proj.mode,
                                      key_heads=first.num_k_heads, value_heads=first.num_v_heads)
        args.label += f"_q{proj.bits}g{proj.group_size}"
        args.precision = (f"{proj.bits}-bit {proj.mode} GDN projections, group size {proj.group_size}, "
                          f"{first.num_k_heads} key and {first.num_v_heads} value heads, BF16 activations")
        args.scope += " with the original affine Q4 weights in both arms"
    if model.model_type == "llama" and cfg.get("_name_or_path") == "openbmb/MiniCPM5-2B":
        args.label = "minicpm5_2b"
    view = model
    if not standalone:
        view = optimize(model, gdn=args.only != "mlp", swiglu=args.only != "gdn")
        vocab = model.model.embed_tokens.weight.shape[0]
        if args.case == "nucleus_request" and not 1 < vocab <= 262144:
            raise ValueError("unsupported nucleus vocabulary")
        if args.case == "nucleus_optimized" and sampling._topk_selection(1, vocab, None, 0.95, mx.bfloat16) != "radix":
            raise ValueError("no qualified nucleus sampler for this vocabulary")
        if (args.case == "sampled" or (args.case == "sampled_optimized"
                and (model is view or (args.top_k, args.top_p) != (20, 0.95)))):
            if sampling._topk_selection(1, vocab, args.top_k, args.top_p, mx.float32) == "full":
                raise ValueError("no qualified sampler for this vocabulary and k/p combination")
        if model is view:
            use_packed = (args.case in ("packed_stock", "packed_once", "sampled_optimized")
                          and inspect_model(model, pack=True).pack)
            if require_view and not use_packed:
                raise ValueError(inspect_model(model, gdn=args.only != "mlp", swiglu=args.only != "gdn").reason)
            args.label += ("_" if use_packed else "_stock_") + device.architecture().removeprefix("applegpu_")
            if args.projection_format is None:
                args.precision = f"stock embedding weights {model.model.embed_tokens.weight.dtype}"
        if (args.case == "prefill" and args.prompt > 1
                and not any(getattr(l, "linear_attn", None) is not getattr(r, "linear_attn", None)
                            for l, r in zip(model.layers, view.layers))):
            raise ValueError("only single-token projections are optimized for this model")
    text = None
    if getattr(args, "prompt_text", None) is not None:
        from tokenizers import Tokenizer
        buf = (args.model / "tokenizer.json").read_bytes()
        files["tokenizer.json"] = hashlib.sha256(buf).hexdigest()
        tokenizer = Tokenizer.from_buffer(buf)
        text = tokenizer, args.prompt_text
        ids = tokenizer.encode(args.prompt_text, add_special_tokens=False).ids
        if not ids or max(ids) >= model.model.embed_tokens.weight.shape[0]:
            raise ValueError("empty prompt or token outside the vocabulary")
        args.prompt = len(ids)
        prompt = mx.array(ids)
    else:
        if args.prompt > model.model.embed_tokens.weight.shape[0]:
            raise ValueError("synthetic prompt exceeds vocabulary")
        prompt = mx.arange(args.prompt)
    mx.eval(prompt)
    prefix = None
    if args.case == "prefix":
        prefix = PromptPrefix(view, prompt[:args.prefix_length])
    elif args.case == "prefix_extend":
        prefix = PromptPrefix(view, prompt[:args.prefix_length], prefill_step_size=args.prefix_length)
    return partial(_measure, args, model, view, prompt, files, prefix, text=text)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    backbone = cli.add_mutually_exclusive_group()
    backbone.add_argument("--text-backbone", choices=tuple(_BACKBONES),
                          help="Override automatic selection of a local text backbone")
    backbone.add_argument("--d3-text", dest="text_backbone", action="store_const", const="d3",
                          help="Alias for --text-backbone d3")
    cli.add_argument("--case", required=True,
                     choices=("inspect", "gdn", "gdn_gates", "gdn_output", "mlp", "mlp_sweep", "mpp", "projections",
                              *_SAMPLING, *_HEADS, "packed_logits", *_PREPARE, "qk", "prefill",
                              "prefix_extend", *_REQUESTS))
    cli.add_argument("--only", choices=("gdn", "mlp"), help="Limit substitutions to one operator")
    inputs = cli.add_mutually_exclusive_group()
    inputs.add_argument("--prompt", type=int, default=32, help="Count of consecutive synthetic prompt IDs")
    inputs.add_argument("--prompt-text", help="Time raw text through output for sampled, sampled_optimized or generate")
    cli.add_argument("--tokens", type=int, default=32, help="Output length for complete generation cases")
    cli.add_argument("--top-k", type=int, choices=(20, 40, 50, 64), help="Bounded sampling requests (default 20)")
    cli.add_argument("--top-p", type=float, choices=(0.9, 0.95, 1.0), help="Bounded sampling requests (default 0.95)")
    cli.add_argument("--weight-id", action="store_true",
                     help="Append a checkpoint hash to distinguish local variants of one model")
    cli.add_argument("--prefix-length", type=int, help="Shared token count for prefix (default L-1)")
    cli.add_argument("--group-columns", action=argparse.BooleanOptionalAction, default=None,
                     help="Override automatic column grouping for the greedy head probes")
    args = cli.parse_args()
    if (args.top_k is not None or args.top_p is not None) and args.case not in _BOUNDED:
        cli.error("--top-k and --top-p require --case sampled or sampled_optimized")
    args.top_k = args.top_k or 20
    args.top_p = args.top_p or 0.95
    if args.prompt_text is not None and (args.case not in (*_BOUNDED, "generate")
                                         or args.tokens < 2 or args.prefix_length is not None):
        cli.error("--prompt-text requires sampled, sampled_optimized or generate, fresh cache and at least two outputs")
    if min(args.prompt, args.tokens) < 1:
        cli.error("prompt and tokens must be positive")
    if args.group_columns is not None and args.case not in _HEADS:
        cli.error("--group-columns applies only to head, head_sweep and head_step")
    if args.case in ("prefix", "prefix_extend") or (
            args.case in _OPTIMIZED and args.prefix_length is not None):
        if args.prefix_length is None:
            args.prefix_length = args.prompt - 1
        if not 0 < args.prefix_length < args.prompt:
            cli.error("prefix requires 0 < prefix length < prompt length")
    elif args.prefix_length is not None:
        cli.error("--prefix-length requires --case prefix, prefix_extend, sampled_optimized or nucleus_optimized")
    if args.only and args.case not in ("inspect", "generate"):
        cli.error("--only applies to --case generate or inspect")
    if args.case == "inspect":
        print(json.dumps(inspect_local(args.model, backbone=args.text_backbone,
                                       gdn=args.only != "mlp", swiglu=args.only != "gdn"), indent=2))
        return
    checkpoint_bench.run(args, __file__, _prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded MLX-LM run · {exc}") from exc
