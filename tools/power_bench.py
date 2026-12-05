#!/usr/bin/env python3
"""Take a power receipt for one metalinfer kernel.

Runs an idle/load/idle window under both measurement locks, samples the machine
power rails with `tools/power.py`, and writes a `metalinfer-power.v1` receipt.
The load is `metalinfer-bench power-loop <kernel> <seconds>`.

    tools/power_bench.py --kernel multirow_gemv_qkv3 --load-seconds 30

The receipt is a whole-machine reading minus the idle baseline, divided by the
number of kernel calls in the load window. Only a run with no foreign benchmark
process, >= 98 % sample coverage on every window, and an idle GPU below 2 W is
marked `"valid": true`. Refuse to commit an invalid receipt; see doc/measure.md.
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

import power  # noqa: E402  -- tools/power.py, next to this file

LOCK1 = "/tmp/enginetailor-metal.lock"
LOCK2 = os.path.expanduser("~/.cache/enginetailor/metal-measure.lock")
FOREIGN = ("apxinf", "anesched", "mlx", "aneops", "mario-harness", "engine-tailor",
           "powermetrics", "axm")
IDLE_GPU_MAX_W = 2.0


def acquire(path: str, deadline: float):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            if time.monotonic() > deadline:
                raise SystemExit("lock timeout on %s" % path)
            time.sleep(1.0)


def foreign_processes() -> list[str]:
    out = subprocess.run(["ps", "-Ao", "comm="], capture_output=True, text=True)
    hits = []
    for comm in out.stdout.splitlines():
        base = os.path.basename(comm.strip()).lower()
        if any(token in base for token in FOREIGN):
            hits.append(comm.strip())
    return sorted(set(hits))


def stop_record(record):
    """Stop the sampler and return None for the caller's handle.

    `power.py record` installs a SIGTERM handler and exits on its own, but bound
    the wait so a stuck child cannot hang a receipt run.
    """
    if record.poll() is None:
        record.terminate()
        try:
            record.wait(timeout=20)
        except subprocess.TimeoutExpired:
            record.kill()
            record.wait()
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--load-seconds", type=float, default=30.0)
    parser.add_argument("--idle-seconds", type=float, default=10.0)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--binary", default="target/release/metalinfer-bench")
    parser.add_argument("--out", default=None)
    parser.add_argument("--wait-s", type=int, default=600, help="lock wait budget")
    parser.add_argument("--keep", action="store_true", help="keep the raw sample and interval files")
    args = parser.parse_args()

    out = Path(args.out or "evidence/receipts/%s-power.json" % args.kernel)
    records = Path(tempfile.mkdtemp(prefix="metalinfer-power-"))
    samples = records / "samples.jsonl"
    intervals = records / "intervals.jsonl"
    summary = records / "summary.json"
    power_py = [sys.executable, str(Path(__file__).with_name("power.py"))]

    foreign = foreign_processes()
    if foreign:
        return fail("foreign benchmark processes are running: %s" % ", ".join(foreign))

    deadline = time.monotonic() + args.wait_s
    held = [acquire(LOCK1, deadline), acquire(LOCK2, deadline)]
    record = None
    try:
        record = subprocess.Popen(
            power_py + ["record", "--interval-ms", str(args.interval_ms), "--out", str(samples)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)  # let the sampler come up before the first interval

        mark(power_py, intervals, "idle_before", ["sleep", str(args.idle_seconds)])
        loop = mark(
            power_py,
            intervals,
            "load",
            [args.binary, "power-loop", args.kernel, str(args.load_seconds)],
            check=False,
        )
        loop_line = parse_loop(loop.stdout)
        if loop.returncode != 0 or loop_line is None:
            return fail("power loop failed: rc=%d\n%s%s" % (loop.returncode, loop.stdout, loop.stderr))
        mark(power_py, intervals, "idle_after", ["sleep", str(args.idle_seconds)])

        record = stop_record(record)

        integrate = subprocess.run(power_py + ["integrate", str(samples), str(intervals),
                                               "--baseline", "idle_before", "--out", str(summary)],
                                  capture_output=True, text=True)
        if integrate.returncode not in (0, 3):
            return fail("integrate failed: rc=%d\n%s" % (integrate.returncode, integrate.stderr))
        data = json.loads(summary.read_text())
        hw = sample_environment(samples)

        receipt = build_receipt(args, loop_line, data, hw, foreign)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=1) + "\n")
        if args.keep:
            print("raw records: %s" % records)
        else:
            shutil.rmtree(records, ignore_errors=True)
        print("receipt: %s" % out)
        if not receipt["valid"]:
            print("WARNING: receipt is not valid: %s" % receipt["notes"], file=sys.stderr)
            return 4
        return 0
    finally:
        if record is not None:
            stop_record(record)
        for handle in reversed(held):
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()
            except OSError:
                pass


def mark(power_py, intervals, label, cmd, *, check: bool = True):
    return subprocess.run(
        power_py + ["mark", "--out", str(intervals), "--label", label, "--"] + cmd,
        capture_output=True,
        text=True,
        check=check,
    )


def parse_loop(stdout: str):
    for line in stdout.splitlines():
        if line.startswith("LOOP "):
            fields = dict(part.split("=", 1) for part in line.split()[1:])
            return {
                "iterations": int(fields["iterations"]),
                "calls": int(fields["calls"]),
                "elapsed_s": float(fields["elapsed_s"]),
            }
    return None


def sample_environment(samples: Path) -> dict:
    """Read the machine identity from the sample stream.

    `power.py` writes the model once it sees the first sample and the macOS
    version in its meta record, so scan both.
    """
    env = {}
    for line in samples.read_text().splitlines():
        record = json.loads(line)
        if record.get("kind") == "meta":
            env["macos"] = record.get("macos")
        elif record.get("kind") == "hw":
            env["hw_model"] = record.get("hw_model")
    return env


def window(data, label):
    records = data["intervals"].get(label)
    return records[0] if records else None


def build_receipt(args, loop, data, hw, foreign) -> dict:
    load = window(data, "load")
    idle_before = window(data, "idle_before")
    idle_after = window(data, "idle_after")
    calls = max(1, loop["calls"])
    ms_per_call = loop["elapsed_s"] * 1000.0 / calls

    coverage = {label: (window(data, label) or {}).get("coverage")
                for label in ("idle_before", "load", "idle_after")}
    coverage_ok = all((value or 0.0) >= power.MIN_COVERAGE for value in coverage.values())

    idle_gpu_w = max(
        [w["mean_w"]["gpu"] for w in (idle_before, idle_after) if w] or [0.0])
    idle_gpu_ok = idle_gpu_w <= IDLE_GPU_MAX_W

    above = (load or {}).get("joules_above_baseline", {})
    j_per_call = {rail: above.get(rail, 0.0) / calls for rail in power.RAILS}

    notes = []
    if foreign:
        notes.append("foreign processes seen: %s" % ", ".join(foreign))
    negative = [rail for rail, value in above.items() if value < 0]
    if negative:
        notes.append("baseline drift made %s energy negative" % ", ".join(negative))
    if not coverage_ok:
        notes.append("sample coverage below %.0f%%" % (power.MIN_COVERAGE * 100))
    if not idle_gpu_ok:
        notes.append("idle GPU power %.0f mW exceeds %.0f mW" % (idle_gpu_w * 1000, IDLE_GPU_MAX_W * 1000))
    valid = coverage_ok and idle_gpu_ok and not foreign and not negative

    return {
        "schema": "metalinfer-power.v1",
        "kernel": args.kernel,
        "valid": valid,
        "notes": "; ".join(notes) if notes else "clean window",
        "host": platform.node(),
        "hw_model": hw.get("hw_model"),
        "macos": hw.get("macos"),
        "interval_ms": args.interval_ms,
        "sampler": power.WRAPPER,
        "locks": [LOCK1, LOCK2],
        "load_seconds": args.load_seconds,
        "idle_seconds": args.idle_seconds,
        "calls": calls,
        "iterations": loop["iterations"],
        "loop_elapsed_s": loop["elapsed_s"],
        "ms_per_call": ms_per_call,
        "coverage": coverage,
        "baseline_mean_w": {rail: (idle_before or {}).get("mean_w", {}).get(rail)
                            for rail in power.RAILS},
        "load_mean_w": (load or {}).get("mean_w"),
        "load_joules": (load or {}).get("joules"),
        "joules_above_baseline": above,
        "j_per_call": j_per_call,
        "edp_gpu_j_s": j_per_call.get("gpu", 0.0) * (ms_per_call / 1000.0),
        "gates": {"coverage_ok": coverage_ok, "idle_gpu_ok": idle_gpu_ok,
                  "no_foreign": not foreign, "no_baseline_drift": not negative},
    }


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
