#!/usr/bin/env python3
"""Compare a frozen local BF16 projection with PyTorch MPS linear operators."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

import metalinfer.torch as mit
from metalinfer._checkpoints import _tensors
from metalinfer.bench_torch import _paired_abba_torch
import checkpoint_bench


def _weights(model, names):
    config = (model / "config.json").read_bytes()
    digests = {"config.json": hashlib.sha256(config).hexdigest()}
    index = model / "model.safetensors.index.json"
    if index.is_file():
        contents = index.read_bytes()
        digests[index.name] = hashlib.sha256(contents).hexdigest()
        mapping = json.loads(contents)["weight_map"]
    else:
        mapping = dict.fromkeys(names, "model.safetensors")
    tensors = []
    headers = {}
    for key in names:
        filename = mapping[key]
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("expected a local safetensors filename")
        path = model / filename
        if path not in headers:
            headers[path] = _tensors(path)
        entry = headers[path][key]
        if entry["dtype"] != "BF16" or len(entry["shape"]) != 2 or min(entry["shape"]) < 1:
            raise ValueError(f"expected a nonempty BF16 matrix for {key}")
        start, stop = entry["data_offsets"]
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            f.seek(8 + length + start)
            raw = bytearray(stop - start)
            if f.readinto(raw) != len(raw):
                raise ValueError(f"short read for {key}")
        digests[key] = hashlib.sha256(raw).hexdigest()
        weight = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(entry["shape"])
        tensors.append(weight.to("mps"))
    return json.loads(config)["model_type"], tensors, digests


def _layer_weights(weight, up, sweep):
    if not sweep:
        return [weight] if up is None else [weight, up]
    if up is None or any(name.count(".layers.0.") != 1 for name in (weight, up)):
        raise ValueError("--sweep requires two layer-zero weights containing '.layers.0.'")
    return [name.replace(".layers.0.", f".layers.{layer}.")
            for layer in range(8) for name in (weight, up)]


def _prepare(args):
    names = _layer_weights(args.weight, args.up, args.sweep)
    family, matrices, digests = _weights(args.model, names)
    n, k = matrices[0].shape
    if any(w.shape != matrices[0].shape for w in matrices):
        raise ValueError("all projections must have the same shape")
    stride = 1 if args.up is None else 2
    weights = [matrices[i:i+stride] for i in range(0, len(matrices), stride)]
    projections = [mit.LosslessBF16(*w) for w in weights]
    packed_nbytes = sum(op.nbytes for op in projections)
    seed = 635
    torch.manual_seed(seed)
    vectors = torch.randn((8, 1, k), dtype=torch.bfloat16).to("mps").unbind(0)
    torch.mps.synchronize()

    examples = list(zip(vectors, projections * (8 // len(projections)), weights * (8 // len(weights)), strict=True))

    def reference(x, w):
        y = F.linear(x, w[0])
        if args.up is None:
            return y
        return F.silu(y) * F.linear(x, w[1])

    def candidate():
        return [op(x) for x, op, _ in examples]

    def baseline():
        return [reference(x, w) for x, _, w in examples]

    def check():
        got = torch.stack(candidate()).float().cpu()
        ref = torch.stack(baseline()).float().cpu()
        rtol = 0.01 if args.up is None else 0.02
        if not torch.allclose(got, ref, rtol=rtol, atol=1e-3):
            raise ValueError(f"MPS projection mismatch, max abs {(got - ref).abs().max().item()}")
        if args.up is None and not torch.equal(got.argmax(-1), ref.argmax(-1)):
            raise ValueError("different argmax on the projected vectors")
        changed = int(torch.sum(got != ref).item())
        return (f"All outputs within rtol {rtol}, atol 0.001, maximum absolute difference "
                f"{(got - ref).abs().max().item():.8g}, {changed}/{got.numel()} values differ"
                + (", all argmax IDs equal" if args.up is None else ""))

    def measure():
        mode = "linear" if args.up is None else "swiglu"
        label = re.sub(r"[^a-zA-Z0-9_]+", "_", family)
        key = hashlib.sha256(json.dumps(names).encode()).hexdigest()[:10]
        layout = "layers 0 through 7" if args.sweep else "one set of weights"
        inner = 2 if n >= 65536 else (8 if args.sweep else 32)
        result = _paired_abba_torch(
            f"mps_{label}_{mode}_{key}", f"8 individual BF16 vectors, K={k}, N={n}, {layout}",
            f"LosslessBF16 {mode}", "PyTorch MPS F.linear" + (
                "" if args.up is None else " twice with F.silu and multiply"),
            candidate, baseline, check, blocks=40, inner=inner,
        )
        result.update(
            schema="metalinfer-mps-projection.v1", case="mps_projection", checkpoint_sha256=digests,
            mode=mode, weights=names, hidden_size=k, outputs=n, packed_nbytes=packed_nbytes, seed=seed,
            projections=len(projections),
            scope=(f"One sweep of eight independent synthetic normal inputs on PyTorch MPS. "
                   f"Excludes loading and preparation of {packed_nbytes} extra bytes. "
                   "FP32 accumulation order can change BF16 rounding."),
        )
        return result

    return measure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    checkpoint_bench.add_options(cli)
    cli.add_argument("--weight", required=True, help="BF16 matrix name or SwiGLU gate matrix name")
    cli.add_argument("--up", help="Matching BF16 up matrix for a SwiGLU projection")
    cli.add_argument("--sweep", action="store_true", help="One gate/up input per layer from 0 through 7")
    with torch.inference_mode():
        checkpoint_bench.run(cli.parse_args(), __file__, _prepare)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Discarded MPS projection run · {exc}") from exc
