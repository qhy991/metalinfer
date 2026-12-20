"""Inspect the installed shaders and check backend availability."""
from __future__ import annotations

import argparse
from importlib.util import find_spec

from . import __version__, list_gpu_kernels


def _check_mlx() -> str:
    import mlx.core as mx

    from .ops import sample_gumbel

    if not mx.metal.is_available() or not hasattr(mx.fast, "metal_kernel"):
        raise RuntimeError("MLX Metal kernels are unavailable")
    token = sample_gumbel(mx.array([0.0, 100.0]), seed=42)
    if token.item() != 1:
        raise RuntimeError("unexpected sampling result")
    return mx.__version__


def _check_torch() -> str:
    import torch

    from .torch import sample_gumbel

    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("PyTorch needs MPS and torch.mps.compile_shader")
    token = sample_gumbel(torch.tensor([0.0, 100.0], device="mps"), seed=42)
    if token.item() != 1:
        raise RuntimeError("unexpected sampling result")
    return torch.__version__


def doctor(backend: str | None) -> int:
    print(f"MetalInfer {__version__} · {len(list_gpu_kernels())} GPU shaders")
    if backend == "mlx-lm":
        if find_spec("mlx_lm") is None:
            print("MLX-LM unavailable. Use Python 3.11+ and install 'metalinfer[mlx-lm]'.")
            return 1
        try:
            import mlx_lm
            from . import device
            from .mlx_lm import unavailable_reason

            version = _check_mlx()
            reason = unavailable_reason()
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            print(f"MLX-LM check failed · {exc}")
            return 1
        available = "Qwen3-0.6B BF16 with pack=True" if device.is_m4() else "inference view available"
        print(f"MLX {version} · MLX-LM {mlx_lm.__version__} · {reason or available}")
        return int(reason is not None)
    passed = failed = 0
    for name, check in (("mlx", _check_mlx), ("torch", _check_torch)):
        if backend and name != backend:
            continue
        if find_spec(name) is None:
            print(f"{name} unavailable. Install the 'metalinfer[{name}]' extra.")
            failed += int(backend is not None)
            continue
        try:
            version = check()
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            print(f"{name} failed · {exc}")
            failed += 1
        else:
            print(f"{name} {version} · sample_gumbel passed")
            passed += 1
    return 0 if passed and not failed else 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="metalinfer", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor", help="Run a GPU smoke test on installed backends")
    check.add_argument("--backend", choices=("mlx", "torch", "mlx-lm"), help="Require and test only this backend")
    catalog = commands.add_parser("list", help="List GPU shader names without loading either backend")
    catalog.add_argument("filter", nargs="?", default="", help="Match part of a shader name")
    models = commands.add_parser("models", help="Inspect local checkpoint headers and find matching probes")
    models.add_argument("paths", nargs="+", metavar="PATH", help="Checkpoint, model folder or HF cache directory")
    models.add_argument("--json", action="store_true", help="Print JSON with probe argument lists")
    inspect = commands.add_parser("inspect", help="Check local MLX-LM layers and lossless storage bounds")
    inspect.add_argument("path", metavar="PATH", help="Local checkpoint directory")
    inspect.add_argument("--text-backbone", choices=("d3", "minicpm-ocr", "qwen3-asr"))
    inspect.add_argument("--only", choices=("gdn", "mlp"), help="Restrict layer substitutions")
    tune = commands.add_parser("tune", help="Compare MLX implementations offline and save local profiles")
    tune.add_argument("--op", choices=("all", "auto", "sampling", "topk", "merge", "mass", "adaptive", "nucleus",
                                      "moe", "packed", "prefill", "paged", "paged-mlx"), default="all")
    tune.add_argument("--case", nargs="+", metavar="VALUE",
                      help="One topk/merge/mass/adaptive case (ROWS VOCAB K P), nucleus case "
                           "(ROWS VOCAB bf16|f16|f32 P TEMPERATURE normal|peaked), "
                           "or paged/paged-mlx case (B HQ HKV D CAPACITY SPLITS)")
    tune.add_argument("--lock", default="/tmp/enginetailor-metal.lock", help="Shared Metal lock file")
    tune.add_argument("--save-dir", default="target/profiles", help="Directory for timestamped JSON profiles")
    args = parser.parse_args()
    if args.command == "models":
        from ._checkpoints import report
        return report(args.paths, args.json)
    if args.command == "inspect":
        import json

        if find_spec("mlx_lm") is None:
            parser.error("inspect requires Python 3.11+ and 'metalinfer[mlx-lm]'")
        try:
            from .mlx_lm import inspect_local
            plan = inspect_local(args.path, backbone=args.text_backbone,
                                 gdn=args.only != "mlp", swiglu=args.only != "gdn")
        except (ImportError, OSError, ValueError, RuntimeError, AttributeError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        print(json.dumps(plan, indent=2))
        return 0
    if args.command == "tune":
        if find_spec("mlx") is None:
            parser.error("tuning requires the 'metalinfer[mlx]' extra")
        from .tune import run
        return run(args.op, args.lock, args.save_dir, case=args.case)
    if args.command == "doctor":
        return doctor(args.backend)
    for name in list_gpu_kernels():
        if args.filter.lower() in name.lower():
            print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
