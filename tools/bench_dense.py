#!/usr/bin/env python3
"""Check BF16 SwiGLU and down projections using local tensor slices and synthetic inputs."""
from __future__ import annotations

import argparse

import mlx.core as mx
import mlx_lm
from mlx_lm.models.activations import swiglu

import metalinfer as mi
from metalinfer import bench
import checkpoint_bench


# Each sweep uses the original weight order. No checkpoint model code is needed.
_MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_LFM = ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2")
_COMPONENTS = {
    "tts-talker": ("qwen3_tts", "talker.model", _MLP),
    "tts-predictor": ("qwen3_tts", "talker.code_predictor.model", _MLP),
    "ocr-jev": ("qwen3_5", "model.language_model", _MLP),
    "d1-text": ("lfm3_vl", "model.language_model", _LFM),
    "lfm3": ("lfm3", "model", _LFM),
    "dflash2": ("qwen3", "", _MLP),
    "minicpm5-shared": ("minicpm5_moe", "model",
                        tuple(f"mlp.shared_experts.{op}_proj" for op in ("gate", "up", "down"))),
    "qwen4-shared": ("qwen4_moe", "model.language_model",
                     tuple(f"mlp.shared_expert.{op}_proj" for op in ("gate", "up", "down"))),
}


def _load(path, component):
    model_type, prefix, names = _COMPONENTS[component]
    shard = None if (path / "model.safetensors.index.json").is_file() else "model.safetensors"
    archive = checkpoint_bench.TensorIndex(path, shard=shard)
    if archive.config.get("model_type") != model_type:
        raise ValueError(f"expected a {model_type} checkpoint for {component}")
    layers = []
    if component == "ocr-jev" and "score.weight" not in archive.files:
        raise ValueError("expected a scoring checkpoint")
    cfg = archive.config
    if component == "dflash2" and (
            cfg.get("architectures") != ["DFlash2DraftModel"]
            or cfg.get("hidden_act") != "silu" or not isinstance(cfg.get("dflash_config"), dict)):
        raise ValueError("expected a DFlash2 draft checkpoint with SwiGLU")
    if component == "minicpm5-shared" and (
            cfg.get("hidden_act") != "silu" or cfg.get("n_shared_experts") != 1):
        raise ValueError("expected MiniCPM5 with one shared SwiGLU expert")
    first = (prefix + "." if prefix else "") + "layers."
    indices = sorted(int(name[len(first):].split(".")[0]) for name in archive.files
                     if name.startswith(first) and name.endswith("." + names[0] + ".weight"))
    start = cfg.get("first_k_dense_replace", 0) if component == "minicpm5-shared" else 0
    end = cfg["num_hidden_layers"] if component in ("minicpm5-shared", "dflash2", "lfm3") else len(indices)
    if not indices or indices != list(range(start, end)):
        raise ValueError(f"expected all consecutive layers in [{start}, {end})")
    for layer in indices:
        weights = []
        for name in names:
            key = f"{first}{layer}.{name}.weight"
            data = archive[key]
            if data.ndim != 2 or data.dtype != mx.bfloat16:
                raise ValueError(f"expected a BF16 matrix for {key}")
            weights.append(data)
        gate, up, down = weights
        if (gate.shape != up.shape or gate.shape != down.shape[::-1]
                or (layers and gate.shape != layers[0][0].shape)):
            raise ValueError(f"inconsistent weight shapes at layer {layer}")
        layers.append((gate, up, down))
    return layers, archive.digests


def _prepare(args):
    layers, digests = _load(args.model, args.component)
    n, k = layers[0][0].shape
    seed = 437
    mx.random.seed(seed)
    inputs = [mx.random.normal((1, 1, k)).astype(mx.bfloat16) for _ in layers]
    mx.eval(inputs, layers)
    metadata = {}
    if args.pack:
        projections, metadata = checkpoint_bench.prepare_packed(
            lambda: mi.LosslessBF16.prepare_many((g, u) for g, u, _ in layers),
            lambda ops: sum(p.nbytes for p in ops),
        )
        metadata.update(case="packed_dense", hidden_size=k, intermediate_size=n)

    def activation(i, x):
        if args.pack:
            return projections[i](x)
        g, u, _ = layers[i]
        return mi.swiglu_gemv(g, u, x)

    def stock():
        return [swiglu(x @ g.T, x @ u.T) @ d.T for x, (g, u, d) in zip(inputs, layers)]

    def candidate():
        return [activation(i, x) @ layers[i][2].T for i, x in enumerate(inputs)]

    def gate():
        for i, (x, (g, u, d)) in enumerate(zip(inputs, layers)):
            a, b = activation(i, x), swiglu(x @ g.T, x @ u.T)
            if not (mx.array_equal(a, b).item() and mx.array_equal(a @ d.T, b @ d.T).item()):
                raise ValueError(f"activation or down projection mismatch at layer {i}")
        return f"Exact BF16 activations and down projections in all {len(layers)} layers"

    def measure():
        name = args.component.replace("-", "_") + "_dense"
        operator = "swiglu_gemv"
        if args.pack:
            name += "_packed"
            operator = "LosslessBF16 gate and up"
        result = bench._paired_abba(
            name, f"{len(layers)} independent BF16 rows, one per weight set, K={k}, N={n}",
            f"{operator} and MLX down projection", "MLX separate projections and MLX-LM SwiGLU",
            candidate, stock, gate, blocks=40, inner=max(2, 32 // len(layers)),
        )
        result.update(
            **metadata, schema="metalinfer-dense.v1", checkpoint_sha256=digests, seed=seed,
            mlx_lm_version=mlx_lm.__version__, component=args.component, layers=len(layers),
            scope=("One sweep over independent dense projections on synthetic normal inputs. "
                   "Includes SwiGLU and each down projection. Excludes all other model work. "
                   "This is an operator comparison using selected weight matrices."),
        )
        if args.pack:
            result["scope"] += (f" Excludes {metadata['packed_nbytes']} bytes of prepared weights. "
                                f"Peak additional active MLX memory was {metadata['pack_peak_nbytes']} bytes.")
        return result

    return measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    cli.add_argument("--component", choices=tuple(_COMPONENTS), required=True)
    cli.add_argument("--pack", action="store_true", help="Prepare lossless BF16 gate and up weights")
    args = cli.parse_args()
    checkpoint_bench.run(args, __file__, _prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded dense run · {exc}") from exc
