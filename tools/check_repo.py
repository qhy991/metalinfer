#!/usr/bin/env python3
"""Repository integrity gate for MetalInfer (pure-CPU, runnable in CI).

Verifies:
1. Every `.metal` file under `kernels/{gpu,ane}` is non-empty, non-truncated,
   has balanced braces, and is indexed in `kernels/gpu/README.md` or `evidence/ane.md`.
2. Every `evidence/receipts/*_vs_mlx.json` and `*_vs_torch_mps.json` has a matching
   `.md` and valid paired AB/BA schema.
3. Every `evidence/receipts/*-power*.json` has `"valid": true` and valid schema.
4. `assets/bench-vs-mlx-{light,dark}.svg` and `assets/bench-vs-torch-mps-{light,dark}.svg`
   match `tools/generate_bench_charts.py` output.
5. `NOTICE` and `LICENSE` exist and are non-empty.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import generate_bench_charts  # noqa: E402


def check_shaders(errors: list[str]) -> tuple[int, int]:
    gpu_readme = (ROOT / "kernels" / "gpu" / "README.md").read_text(encoding="utf-8")
    ane_doc = (ROOT / "evidence" / "ane.md").read_text(encoding="utf-8")

    gpu_files = sorted((ROOT / "kernels" / "gpu").glob("*.metal"))
    ane_files = sorted((ROOT / "kernels" / "ane").glob("*.metal"))
    if not gpu_files:
        errors.append("no GPU .metal files found")
    for path in gpu_files + ane_files:
        text = path.read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("//")]
        if len(lines) < 1:
            errors.append(f"{path.relative_to(ROOT)}: suspiciously short ({len(lines)} code lines)")
        if text.count("{") != text.count("}"):
            errors.append(
                f"{path.relative_to(ROOT)}: unbalanced braces ({{={text.count('{')}, }}={text.count('}')})"
            )
        if path.parent.name == "gpu" and f"`{path.name}`" not in gpu_readme:
            errors.append(f"{path.relative_to(ROOT)}: missing from kernels/gpu/README.md")
        if path.parent.name == "ane" and path.name not in ane_doc:
            errors.append(f"{path.relative_to(ROOT)}: missing from evidence/ane.md")
    return len(gpu_files), len(ane_files)


def check_receipts(errors: list[str]) -> tuple[int, int, int]:
    rdir = ROOT / "evidence" / "receipts"
    vs_mlx_count = 0
    vs_torch_count = 0
    power_count = 0
    for p in sorted(rdir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{p.name}: invalid JSON ({exc})")
            continue
        if p.name.endswith("_vs_mlx.json"):
            vs_mlx_count += 1
            md = p.with_suffix(".md")
            if not md.is_file():
                errors.append(f"{p.name}: missing companion {md.name}")
            for key in ("kernel", "device", "architecture", "mlx_version", "shape", "parity", "blocks", "wins", "candidate_stats", "baseline_stats"):
                if key not in data:
                    errors.append(f"{p.name}: missing key `{key}`")
            if data.get("blocks", 0) < 20:
                errors.append(f"{p.name}: blocks={data.get('blocks')} < 20")
        elif p.name.endswith("_vs_torch_mps.json"):
            vs_torch_count += 1
            md = p.with_suffix(".md")
            if not md.is_file():
                errors.append(f"{p.name}: missing companion {md.name}")
            for key in ("kernel", "backend", "device", "architecture", "torch_version", "shape", "parity", "blocks", "wins", "candidate_stats", "baseline_stats"):
                if key not in data:
                    errors.append(f"{p.name}: missing key `{key}`")
            if data.get("blocks", 0) < 20:
                errors.append(f"{p.name}: blocks={data.get('blocks')} < 20")
        elif "power" in p.name:
            power_count += 1
            schema = data.get("schema")
            if schema not in ("metalinfer-power.v1", "metalinfer-power-paired.v1"):
                errors.append(f"{p.name}: unexpected power schema `{schema}`")
            if data.get("valid") is not True:
                errors.append(f"{p.name}: invalid power receipt committed (`valid={data.get('valid')}`)")
    return vs_mlx_count, vs_torch_count, power_count


def check_charts(errors: list[str]) -> None:
    for theme in ("light", "dark"):
        expected = generate_bench_charts.render_vs_mlx_svg(theme)
        actual = (ROOT / "assets" / f"bench-vs-mlx-{theme}.svg").read_text(encoding="utf-8")
        if actual != expected:
            errors.append(
                f"assets/bench-vs-mlx-{theme}.svg is out of sync with evidence/receipts/*.json "
                "(re-run `python3 tools/generate_bench_charts.py`)"
            )
        expected_t = generate_bench_charts.render_vs_torch_mps_svg(theme)
        actual_t = (ROOT / "assets" / f"bench-vs-torch-mps-{theme}.svg").read_text(encoding="utf-8")
        if actual_t != expected_t:
            errors.append(
                f"assets/bench-vs-torch-mps-{theme}.svg is out of sync with evidence/receipts/*_vs_torch_mps.json "
                "(re-run `python3 tools/generate_bench_charts.py`)"
            )


def check_legal(errors: list[str]) -> None:
    for fname in ("LICENSE", "NOTICE", "AGENTS.md", "CONTRIBUTING.md", "doc/measure.md"):
        p = ROOT / fname
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"missing or empty required file: {fname}")


def main() -> int:
    errors: list[str] = []
    n_gpu, n_ane = check_shaders(errors)
    n_mlx, n_torch, n_pow = check_receipts(errors)
    check_charts(errors)
    check_legal(errors)
    if errors:
        print(f"REPO CHECK FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(
        f"REPO CHECK PASS: {n_gpu} GPU shaders, {n_ane} ANE shaders, "
        f"{n_mlx} vs-MLX receipts, {n_torch} vs-PyTorch-MPS receipts, "
        f"{n_pow} valid power receipts, charts synced."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
