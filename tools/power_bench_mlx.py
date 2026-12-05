#!/usr/bin/env python3
"""Take a same-run paired power & EDP receipt: MetalInfer vs Stock MLX.

Brackets four marked windows inside one uninterrupted `ane-powermetrics`
recording under both measurement locks:
    idle_before -> candidate (MetalInfer) -> baseline (MLX stock) -> idle_after

Writes `evidence/receipts/<op>-power-vs-mlx.json` with schema
`metalinfer-power-paired.v1`. Only runs with >=98% coverage on all four
windows, idle GPU <= 2 W, no foreign benchmark process, and positive net
energy above baseline on both arms are marked `"valid": true`.

Usage:
    uv run python tools/power_bench_mlx.py --op h3_qkv_rope_bf16 --load-seconds 15
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import power  # noqa: E402
import power_bench  # noqa: E402


def _make_workloads(op: str):
    """Build (shape, cand_fn, base_fn, batch) for a registered MLX benchmark op."""
    import mlx.core as mx
    import metalinfer as mi

    if op == "h3_qkv_rope_bf16":
        mx.random.seed(19)
        seq, heads, d, rh = 1024, 24, 128, 64
        qkv = (mx.random.normal((seq, 3 * heads * d)) * 0.25).astype(mx.bfloat16)
        qw = (mx.random.normal((d,)) * 0.1 + 1.0).astype(mx.bfloat16)
        kw = (mx.random.normal((d,)) * 0.1 + 1.0).astype(mx.bfloat16)
        ang = mx.random.normal((seq, rh)).astype(mx.float32)
        rcos = mx.cos(ang).astype(mx.bfloat16)
        rsin = mx.sin(ang).astype(mx.bfloat16)
        mx.eval(qkv, qw, kw, rcos, rsin)
        cand = lambda: mi.h3_qkv_rope_bf16(qkv, qw, kw, rcos, rsin, num_heads=heads, grouped=False, eps=1e-6)
        def base():
            q_raw, k_raw, v_raw = mx.split(qkv.reshape(seq, 3, heads, d), 3, axis=1)
            q_n = mx.fast.rms_norm(q_raw.squeeze(1), qw, 1e-6).astype(mx.float32)
            k_n = mx.fast.rms_norm(k_raw.squeeze(1), kw, 1e-6).astype(mx.float32)
            c = rcos.astype(mx.float32)[:, None, :]
            s = rsin.astype(mx.float32)[:, None, :]
            q_o = mx.concatenate([q_n[..., :rh] * c - q_n[..., rh:] * s, q_n[..., rh:] * c + q_n[..., :rh] * s], axis=-1).astype(mx.bfloat16)
            k_o = mx.concatenate([k_n[..., :rh] * c - k_n[..., rh:] * s, k_n[..., rh:] * c + k_n[..., :rh] * s], axis=-1).astype(mx.bfloat16)
            return q_o, k_o, v_raw.squeeze(1)
        return f"SEQ={seq}, H={heads}, D={d}, ROPE_HALF={rh}, BF16", cand, base, 32

    if op == "gdn_fused_prep":
        mx.random.seed(11)
        length, hk, hv, dk, dv, s = 512, 16, 16, 128, 128, 4
        c = 2 * hk * dk + hv * dv
        x = (mx.random.normal((1, length, c)) * 0.25).astype(mx.bfloat16)
        w = (mx.random.normal((c, s)) * 0.25).astype(mx.bfloat16)
        w_conv = w.astype(mx.float32).reshape(c, s, 1)
        kd = hk * dk
        qs = dk ** -0.5
        mx.eval(x, w, w_conv)
        cand = lambda: mi.gdn_fused_prep(x, w, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, eps=1e-6)
        def base():
            x_pad = mx.pad(x.astype(mx.float32), [(0, 0), (s - 1, 0), (0, 0)])
            conv = mx.conv1d(x_pad, w_conv, groups=c)
            act = conv * mx.sigmoid(conv)
            q_raw = act[:, :, :kd].reshape(1, length, hk, dk)
            k_raw = act[:, :, kd : 2 * kd].reshape(1, length, hk, dk)
            v_o = act[:, :, 2 * kd :].reshape(1, length, hv, dv).astype(mx.bfloat16)
            q_o = (q_raw * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * qs).astype(mx.bfloat16)
            k_o = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(mx.bfloat16)
            return q_o, k_o, v_o
        return f"T={length}, Hk={hk}, Hv={hv}, Dk={dk}, Dv={dv}, S={s}, C={c}, BF16", cand, base, 32

    if op == "h3_quantize_bf16_int8_rows":
        mx.random.seed(22)
        rows, width = 1024, 3072
        x = (mx.random.normal((rows, width)) * 1.5).astype(mx.bfloat16)
        mx.eval(x)
        cand = lambda: mi.h3_quantize_bf16_int8_rows(x)
        def base():
            xf = x.astype(mx.float32)
            ma = mx.max(mx.abs(xf), axis=-1, keepdims=True)
            s = mx.where(ma > 0, ma / 127.0, 1.0 / 127.0).squeeze(-1)
            inv = mx.where(ma > 0, 127.0 / ma, 127.0)
            q = mx.clip(mx.round(xf * inv), -127, 127).astype(mx.int8)
            return q, s
        return f"R={rows}, W={width}, BF16 -> INT8", cand, base, 32

    if op == "interleaved_qk_norm_rope":
        mx.random.seed(13)
        b, l, h, d = 1, 1024, 24, 128
        q = (mx.random.normal((b, l, h * d)) * 0.25).astype(mx.bfloat16)
        k = (mx.random.normal((b, l, h * d)) * 0.25).astype(mx.bfloat16)
        wq = (mx.random.normal((d,)) * 0.25 + 1.0).astype(mx.bfloat16)
        wk = (mx.random.normal((d,)) * 0.25 + 1.0).astype(mx.bfloat16)
        ang = mx.random.normal((l, d // 2)).astype(mx.float32)
        cos_t, sin_t = mx.cos(ang), mx.sin(ang)
        c_b, s_b = cos_t.reshape(1, l, 1, d // 2), sin_t.reshape(1, l, 1, d // 2)
        mx.eval(q, k, wq, wk, cos_t, sin_t, c_b, s_b)
        cand = lambda: mi.interleaved_qk_norm_rope(q, k, wq, wk, cos_t, sin_t, num_heads=h, head_dim=d)
        def _rot(t):
            tf = t.astype(mx.float32)
            a, bb = tf[..., 0::2], tf[..., 1::2]
            return mx.stack([a * c_b - bb * s_b, a * s_b + bb * c_b], axis=-1).reshape(b, l, h, d).transpose(0, 2, 1, 3).astype(t.dtype)
        def base():
            return _rot(mx.fast.rms_norm(q.reshape(b, l, h, d), wq, 1e-6)), _rot(mx.fast.rms_norm(k.reshape(b, l, h, d), wk, 1e-6))
        return f"B={b}, L={l}, H={h}, D={d}, BF16", cand, base, 24

    raise SystemExit(f"unsupported --op `{op}`")


def _run_arm_subprocess(op: str, arm: str, seconds: float) -> int:
    import mlx.core as mx
    _, cand, base, batch = _make_workloads(op)
    fn = cand if arm == "candidate" else base
    for _ in range(4):
        mx.eval(fn())
    t0 = time.perf_counter()
    iters = 0
    while time.perf_counter() - t0 < seconds:
        outs = [fn() for _ in range(batch)]
        mx.eval(*outs)
        iters += 1
    elapsed = time.perf_counter() - t0
    print(f"LOOP kernel={op}:{arm} iterations={iters} calls={iters * batch} elapsed_s={elapsed:.3f}")
    return 0


def build_paired_receipt(args, shape: str, mlx_version: str, cand_loop: dict, base_loop: dict, data: dict, hw: dict, foreign: list[str]) -> dict:
    idle_before = power_bench.window(data, "idle_before")
    idle_after = power_bench.window(data, "idle_after")
    cand_w = power_bench.window(data, "candidate")
    base_w = power_bench.window(data, "baseline")

    coverage = {
        label: (power_bench.window(data, label) or {}).get("coverage")
        for label in ("idle_before", "candidate", "baseline", "idle_after")
    }
    coverage_ok = all((v or 0.0) >= power.MIN_COVERAGE for v in coverage.values())
    idle_gpu_w = max([w["mean_w"]["gpu"] for w in (idle_before, idle_after) if w] or [0.0])
    idle_gpu_ok = idle_gpu_w <= power_bench.IDLE_GPU_MAX_W

    def _arm_summary(loop: dict, win: dict | None) -> tuple[dict, list[str]]:
        calls = max(1, loop["calls"])
        ms_per_call = loop["elapsed_s"] * 1000.0 / calls
        above = (win or {}).get("joules_above_baseline", {})
        j_per_call = {rail: above.get(rail, 0.0) / calls for rail in power.RAILS}
        total_j_per_call = sum(j_per_call.values())
        neg = [rail for rail, val in above.items() if val < 0]
        return {
            "calls": calls,
            "iterations": loop["iterations"],
            "loop_elapsed_s": loop["elapsed_s"],
            "ms_per_call": ms_per_call,
            "load_mean_w": (win or {}).get("mean_w"),
            "joules_above_baseline": above,
            "j_per_call": j_per_call,
            "total_j_per_call": total_j_per_call,
            "edp_gpu_j_s": j_per_call.get("gpu", 0.0) * (ms_per_call / 1000.0),
            "edp_total_j_s": total_j_per_call * (ms_per_call / 1000.0),
        }, neg

    c_arm, c_neg = _arm_summary(cand_loop, cand_w)
    b_arm, b_neg = _arm_summary(base_loop, base_w)

    def _ratio(num: float, den: float) -> float:
        return num / den if den > 0 else 0.0

    def _delta_pct(cand_v: float, base_v: float) -> float:
        return ((cand_v - base_v) / base_v * 100.0) if base_v > 0 else 0.0

    comparison = {
        "latency_speedup": _ratio(b_arm["ms_per_call"], c_arm["ms_per_call"]),
        "gpu_energy_delta_pct": _delta_pct(c_arm["j_per_call"]["gpu"], b_arm["j_per_call"]["gpu"]),
        "total_energy_delta_pct": _delta_pct(c_arm["total_j_per_call"], b_arm["total_j_per_call"]),
        "gpu_energy_reduction_x": _ratio(b_arm["j_per_call"]["gpu"], c_arm["j_per_call"]["gpu"]),
        "total_energy_reduction_x": _ratio(b_arm["total_j_per_call"], c_arm["total_j_per_call"]),
        "edp_gpu_speedup": _ratio(b_arm["edp_gpu_j_s"], c_arm["edp_gpu_j_s"]),
        "edp_total_speedup": _ratio(b_arm["edp_total_j_s"], c_arm["edp_total_j_s"]),
    }

    notes = []
    if foreign:
        notes.append("foreign processes seen: " + ", ".join(foreign))
    if c_neg:
        notes.append("baseline drift made candidate %s energy negative" % ", ".join(c_neg))
    if b_neg:
        notes.append("baseline drift made baseline %s energy negative" % ", ".join(b_neg))
    if not coverage_ok:
        notes.append("sample coverage below %.0f%%" % (power.MIN_COVERAGE * 100))
    if not idle_gpu_ok:
        notes.append("idle GPU power %.0f mW exceeds %.0f mW" % (idle_gpu_w * 1000, power_bench.IDLE_GPU_MAX_W * 1000))
    valid = coverage_ok and idle_gpu_ok and not foreign and not c_neg and not b_neg

    return {
        "schema": "metalinfer-power-paired.v1",
        "op": args.op,
        "shape": shape,
        "mlx_version": mlx_version,
        "valid": valid,
        "notes": "; ".join(notes) if notes else "clean paired window",
        "host": platform.node(),
        "hw_model": hw.get("hw_model"),
        "macos": hw.get("macos"),
        "interval_ms": args.interval_ms,
        "sampler": power.WRAPPER,
        "locks": [power_bench.LOCK1, power_bench.LOCK2],
        "load_seconds": args.load_seconds,
        "idle_seconds": args.idle_seconds,
        "coverage": coverage,
        "baseline_mean_w": {rail: (idle_before or {}).get("mean_w", {}).get(rail) for rail in power.RAILS},
        "candidate": c_arm,
        "baseline": b_arm,
        "comparison": comparison,
        "gates": {
            "coverage_ok": coverage_ok,
            "idle_gpu_ok": idle_gpu_ok,
            "no_foreign": not foreign,
            "no_baseline_drift": not c_neg and not b_neg,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", required=True)
    parser.add_argument("--load-seconds", type=float, default=15.0)
    parser.add_argument("--idle-seconds", type=float, default=10.0)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--out", default=None)
    parser.add_argument("--wait-s", type=int, default=600)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--internal-run-arm", choices=["candidate", "baseline"], default=None)
    args = parser.parse_args()

    if args.internal_run_arm is not None:
        return _run_arm_subprocess(args.op, args.internal_run_arm, args.load_seconds)

    import mlx.core as mx
    shape, _, _, _ = _make_workloads(args.op)
    mlx_ver = mx.__version__

    out = Path(args.out or f"evidence/receipts/{args.op}-power-vs-mlx.json")
    records = Path(tempfile.mkdtemp(prefix="metalinfer-power-paired-"))
    samples = records / "samples.jsonl"
    intervals = records / "intervals.jsonl"
    summary = records / "summary.json"
    power_py = [sys.executable, str(Path(__file__).with_name("power.py"))]
    self_py = [sys.executable, str(Path(__file__).resolve())]

    foreign = power_bench.foreign_processes()
    if foreign:
        return power_bench.fail("foreign benchmark processes are running: %s" % ", ".join(foreign))

    deadline = time.monotonic() + args.wait_s
    held = [power_bench.acquire(power_bench.LOCK1, deadline), power_bench.acquire(power_bench.LOCK2, deadline)]
    record = None
    try:
        record = subprocess.Popen(
            power_py + ["record", "--interval-ms", str(args.interval_ms), "--out", str(samples)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(1.0)

        power_bench.mark(power_py, intervals, "idle_before", ["sleep", str(args.idle_seconds)])
        cand_proc = power_bench.mark(
            power_py, intervals, "candidate",
            self_py + ["--op", args.op, "--load-seconds", str(args.load_seconds), "--internal-run-arm", "candidate"],
            check=False,
        )
        cand_loop = power_bench.parse_loop(cand_proc.stdout)
        if cand_proc.returncode != 0 or cand_loop is None:
            return power_bench.fail("candidate loop failed: rc=%d\n%s%s" % (cand_proc.returncode, cand_proc.stdout, cand_proc.stderr))

        base_proc = power_bench.mark(
            power_py, intervals, "baseline",
            self_py + ["--op", args.op, "--load-seconds", str(args.load_seconds), "--internal-run-arm", "baseline"],
            check=False,
        )
        base_loop = power_bench.parse_loop(base_proc.stdout)
        if base_proc.returncode != 0 or base_loop is None:
            return power_bench.fail("baseline loop failed: rc=%d\n%s%s" % (base_proc.returncode, base_proc.stdout, base_proc.stderr))

        power_bench.mark(power_py, intervals, "idle_after", ["sleep", str(args.idle_seconds)])
        record = power_bench.stop_record(record)

        subprocess.run(
            power_py + ["integrate", str(samples), str(intervals), "--baseline", "idle_before", "--out", str(summary)],
            check=True, stdout=subprocess.DEVNULL,
        )
        data = json.loads(summary.read_text(encoding="utf-8"))
        hw = power_bench.sample_environment(samples)
        receipt = build_paired_receipt(args, shape, mlx_ver, cand_loop, base_loop, data, hw, foreign)

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
        print(f"receipt: {out}")
        if not receipt["valid"]:
            print(f"WARNING: paired receipt is not valid: {receipt['notes']}", file=sys.stderr)
            return 4
        cmp = receipt["comparison"]
        print(
            f"PAIRED PASS {args.op}: latency={cmp['latency_speedup']:.2f}x  "
            f"gpu_energy={cmp['gpu_energy_delta_pct']:+.1f}% ({cmp['gpu_energy_reduction_x']:.2f}x)  "
            f"total_energy={cmp['total_energy_delta_pct']:+.1f}% ({cmp['total_energy_reduction_x']:.2f}x)  "
            f"edp_total={cmp['edp_total_speedup']:.2f}x"
        )
        return 0
    finally:
        if record is not None:
            power_bench.stop_record(record)
        if not args.keep:
            shutil.rmtree(records, ignore_errors=True)
        for handle in held:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
