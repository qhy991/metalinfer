#!/usr/bin/env python3
"""Check 128-channel BF16 Q/K preparation and attention on local encoder weights."""
from __future__ import annotations

import argparse
import math

import mlx.core as mx

import metalinfer as mi
from metalinfer import _projections
from metalinfer import bench, ops
from metalinfer._rope import _can_project_qk
import checkpoint_bench


CASES = ("text_qk", "text_attention", "text_project", "text_project_steps",
         "text_qkv_attention", "text_mlp", "text_mlp_tiles")


def _layout(args):
    if not (args.model / "config.json").exists():
        from metalinfer._checkpoints import mflux_text_layout

        # This archive has no model configuration. Use only dimensions
        # checked against the index and the actual BF16 tensor headers.
        layout = mflux_text_layout(args.model)
        if not 0 <= args.layer < layout["num_hidden_layers"]:
            raise ValueError("layer outside the indexed MFLUX text encoder")
        tensors = checkpoint_bench.TensorIndex(args.model, index_only=True)
        return ("mflux", tensors, layout, f"layers.{args.layer}.", 1e-6,
                "MFLUX text weights without a config. RMS epsilon 1e-6 and causal masking "
                "are probe settings, not inferred model attributes.")
    tensors = checkpoint_bench.TensorIndex(args.model)
    text = tensors.config.get("text_config", {})
    if (tensors.config.get("model_type") != "qwen3_vl" or text.get("model_type") != "qwen3_vl_text"
            or text.get("head_dim") != 128 or text.get("attention_bias", False)
            or text.get("rope_scaling", {}).get("rope_type", "default") != "default"
            or not 0 <= args.layer < text["num_hidden_layers"]):
        raise ValueError("expected an indexed Qwen3-VL text encoder with 128-wide heads")
    return ("h3", tensors, text, f"model.language_model.layers.{args.layer}.",
            text["rms_norm_eps"], "Qwen3-VL text encoder.")


def _mlp(args, layout, weight, raw, eps):
    from mlx_lm.models.activations import swiglu

    width, hidden = layout["hidden_size"], layout["intermediate_size"]
    norm = weight("post_attention_layernorm", (width,))
    gate = weight("mlp.gate_proj", (hidden, width))
    up = weight("mlp.up_proj", (hidden, width))
    x = mx.fast.rms_norm(raw, norm, eps)
    mx.eval(x)
    op = mi.swiglu_gemv if args.rows == 1 else mi.mpp_swiglu_gemm

    def stock():
        return swiglu(x @ gate.T, x @ up.T)

    def candidate():
        return op(gate, up, x)

    reference = stock
    baseline = "MLX gate and up projections with MLX-LM SwiGLU"
    if args.case == "text_mlp_tiles":
        if _projections.swiglu_stripe(args.rows, hidden, width) == 1:
            raise ValueError("no alternate tile order for this shape")

        def reference():
            return ops._mpp_swiglu_gemm(gate, up, x, 1)

        baseline = "MetalInfer MPP, one input row tile per stripe"

    def check():
        expected = stock()
        if not mx.array_equal(candidate(), expected).item() or (
                reference is not stock and not mx.array_equal(reference(), expected).item()):
            raise ValueError("SwiGLU result differs from MLX-LM")
        return "All BF16 activations match MLX-LM"

    return dict(
        shape=f"R={args.rows}, W={width}, FFN={hidden}, BF16, eps={eps}",
        candidate_desc=op.__name__, baseline_desc=baseline,
        candidate_fn=candidate, baseline_fn=reference, parity_fn=check,
        inner=max(2, min(8, 1024 // args.rows)),
    ), "Gate and up projections with a SwiGLU activation. Excludes the down projection."


def _attention(args, text, weight, raw, eps, tensors):
    hq, hk, width = text["num_attention_heads"], text["num_key_value_heads"], text["hidden_size"]
    rows = args.rows
    base, freqs = text.get("rope_theta"), None
    if base is None:
        inv = tensors["rotary_emb.inv_freq"]
        if (inv.dtype != mx.float32 or inv.shape != (64,)
                or not mx.all(mx.isfinite(inv) & (inv > 0)).item()):
            raise ValueError("expected 64 positive FP32 rotary frequencies")
        freqs = mx.reciprocal(inv)
    else:
        base = float(base)
        if not math.isfinite(base) or base <= 0:
            raise ValueError("invalid RoPE base")
    x = mx.fast.rms_norm(raw, weight("input_layernorm", (width,)), eps)
    qw = weight("self_attn.q_norm", (128,))
    kw = weight("self_attn.k_norm", (128,))
    proj_q = weight("self_attn.q_proj", (hq * 128, width))
    proj_k = weight("self_attn.k_proj", (hk * 128, width))

    def project():
        return ((x @ proj_q.T).reshape(1, rows, hq, 128), (x @ proj_k.T).reshape(1, rows, hk, 128))

    def rope(y):
        return mx.fast.rope(y, 128, traditional=False, base=base, freqs=freqs, scale=1.0, offset=0)

    q, k = project()
    basis = mx.concatenate([mx.ones(64), mx.zeros(64)])
    table = rope(mx.broadcast_to(basis, (1, 1, rows, 128)))[0, 0]
    mx.eval(q, k, table, x)
    attention = args.case in ("text_attention", "text_qkv_attention")
    if attention:
        value = weight("self_attn.v_proj", (hk * 128, width))

        def project_v():
            return (x @ value.T).reshape(1, rows, hk, 128).swapaxes(1, 2)

        v = project_v()
        mx.eval(v)

    include_projection = args.case in ("text_project", "text_project_steps", "text_qkv_attention")
    mpp = include_projection and _can_project_qk(1, rows, width, hq, hk, 128)
    steps = args.case == "text_project_steps"
    if steps and not mpp:
        raise ValueError("no qualified single-dispatch Q/K projection for this layout")

    def run(mode):
        if mode == "candidate" and include_projection:
            a, b = mi.project_qk_norm_rope(x, proj_q, proj_k, qw, kw, table, eps=eps)
        else:
            a, b = project() if include_projection else (q, k)
            if mode == "stock":
                a = rope(mx.fast.rms_norm(a, qw, eps).swapaxes(1, 2))
                b = rope(mx.fast.rms_norm(b, kw, eps).swapaxes(1, 2))
            else:
                a, b = mi.split_qk_norm_rope(a, b, qw, kw, table, eps=eps)
        if attention:
            values = project_v() if args.case == "text_qkv_attention" else v
            return (mx.fast.scaled_dot_product_attention(a, b, values, scale=128**-0.5, mask="causal"),)
        return a, b

    def check():
        expected = run("stock")
        for mode in (("candidate", "steps") if steps else ("candidate",)):
            for a, b in zip(run(mode), expected, strict=True):
                if a.shape != b.shape or a.dtype != b.dtype or not mx.array_equal(a, b).item():
                    raise ValueError("text-encoder outputs differ")
        return "All BF16 text-encoder operator outputs equal MLX"

    scope = {
        "text_qk": "Starts at the precomputed Q and K projections.",
        "text_attention": "Starts at the precomputed Q, K and V projections. Includes causal attention.",
        "text_project": "Includes the Q and K projections, starting from the same normalized input.",
        "text_project_steps": "Includes both projections, Q/K normalization and rotation.",
        "text_qkv_attention": "Includes the Q, K and V projections and causal attention.",
    }[args.case]
    rotary = f"base={base}" if base is not None else "checkpoint rotary frequencies"
    return dict(
        shape=f"R={rows}, W={width}, heads={hq}/{hk}, D=128, BF16, eps={eps}, {rotary}",
        candidate_desc=("MetalInfer MPP Q/K projections with RMSNorm and rotation"
                        if mpp else "MetalInfer split Q/K normalization and rotation"),
        baseline_desc=("MLX projections followed by MetalInfer split_qk_norm_rope"
                       if steps else "MLX RMSNorm and RoPE on each projection"),
        candidate_fn=lambda: run("candidate"), baseline_fn=lambda: run("steps" if steps else "stock"),
        parity_fn=check,
        inner=max(2, min(16, 8192 // rows)),
    ), scope + " Text positions start at zero. Excludes reusable FP32 table preparation."


def prepare(args):
    family, tensors, text, prefix, eps, description = _layout(args)
    seed = 323
    mx.random.seed(seed)

    def weight(name, shape):
        w = tensors[f"{prefix}{name}.weight"]
        if w.dtype != mx.bfloat16 or w.shape != shape:
            raise ValueError(f"expected a BF16 {name} tensor of shape {shape}")
        return w

    raw = mx.random.normal((1, args.rows, text["hidden_size"])).astype(mx.bfloat16)
    if args.case in ("text_mlp", "text_mlp_tiles"):
        case, scope = _mlp(args, text, weight, raw, eps)
    else:
        case, scope = _attention(args, text, weight, raw, eps, tensors)

    def measure():
        name = f"{family}_l{args.layer}_{args.case}_r{args.rows}"
        result = bench._paired_abba(name=name, blocks=40, **case)
        result.update(schema=f"metalinfer-{family}.v1", checkpoint_sha256=tensors.digests,
                      seed=seed, layer=args.layer, case=args.case, rows=args.rows, rms_eps=eps,
                      scope=(f"{description} {scope} Synthetic input. Excludes input normalization, "
                             "image processing and the rest of the encoder."))
        return result

    return measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    cli.add_argument("--case", choices=CASES, default="text_qk")
    cli.add_argument("--layer", type=int, default=0)
    cli.add_argument("--rows", type=int, default=1024)
    args = cli.parse_args()
    if args.rows <= 0:
        cli.error("--rows must be positive")
    checkpoint_bench.run(args, __file__, prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded encoder run · {exc}") from exc
