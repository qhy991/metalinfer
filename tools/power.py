#!/usr/bin/env python3
"""Whole-machine power sampling for metalinfer kernels.

Samples a macOS power rail via `ane-powermetrics` (a NOPASSWD sudoers wrapper
around Apple's `powermetrics`), marks request intervals against the host clock,
and prorates each sample's energy over each interval.

  power.py record --interval-ms 100 --seconds N --out samples.jsonl
      Streams the wrapper and stamps every sample with the host clock when it
      arrives. The plist `timestamp` has 1 s resolution, so it is not used for
      alignment. A sample covers `[t_arrive_ns - elapsed_ns, t_arrive_ns]`.

  power.py mark --out intervals.jsonl --label LABEL -- CMD ...
      Runs CMD and appends `{label, t0_ns, t1_ns, rc}`. Use `--label idle --
      sleep 10` for an idle baseline window.

  power.py integrate samples.jsonl intervals.jsonl [--baseline idle] [--out summary.json]
      Prorates each sample's energy by its overlap with each interval. Reports
      joules and mean watts per rail, subtracts the baseline label's mean watts
      over each interval when `--baseline` is given, and flags intervals whose
      sample coverage is below 98 %.

Power is a whole-machine reading. Record only while holding both measurement
locks and after checking that nothing else uses the GPU or ANE; a machine-wide
number that includes a foreign benchmark is not a kernel measurement.

Adapted from the ane-weave energy sampler (`receipts/E2/pm.py`); see NOTICE.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import plistlib
import select
import signal
import subprocess
import sys
import time

WRAPPER = os.environ.get("METALINFER_POWERMETRICS", "/usr/local/sbin/ane-powermetrics")
RAILS = ("cpu", "gpu", "ane")
MIN_COVERAGE = 0.98


def sample_row(segment: bytes, t_arrive_ns: int):
    payload = plistlib.loads(segment)
    proc = payload.get("processor", {})
    row = {
        "t_arrive_ns": t_arrive_ns,
        "elapsed_ns": int(payload["elapsed_ns"]),
        "ts": str(payload.get("timestamp")),
    }
    for rail in RAILS:
        row[rail + "_mw"] = float(proc.get(rail + "_power", 0.0))
        row[rail + "_mj"] = float(proc.get(rail + "_energy", 0.0))
    row["combined_mw"] = float(proc.get("combined_power", 0.0))
    return row, payload


def stop_child(child):
    """Stop the sampler child and its process group.

    The wrapper survives a SIGTERM to the immediate `sudo` process, so signal
    the whole group the child leads (start_new_session makes it a group leader)
    and only escalate to SIGKILL if the graceful stop times out.
    """
    if child.poll() is None:
        try:
            os.killpg(os.getpgid(child.pid), signal.SIGTERM)
        except OSError:
            child.terminate()
    try:
        child.wait(timeout=2.5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(child.pid), signal.SIGKILL)
        except OSError:
            child.kill()
        child.wait()


def cmd_record(args):
    samples = 360000 if args.seconds is None else max(1, int(args.seconds * 1000 / args.interval_ms) + 5)
    child = subprocess.Popen(
        ["sudo", "-n", WRAPPER, str(args.interval_ms), str(samples)],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    deadline = None if args.seconds is None else time.monotonic() + args.seconds
    stop = {"flag": False}

    def on_signal(_sig, _frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    fd = child.stdout.fileno()
    buffer = b""
    count = 0
    with open(args.out, "w") as out:
        meta = {
            "kind": "meta",
            "host": platform.node(),
            "macos": platform.mac_ver()[0],
            "interval_ms": args.interval_ms,
            "started_ns": time.time_ns(),
            "pid": os.getpid(),
        }
        out.write(json.dumps(meta) + "\n")

        def emit(segment, t_ns):
            nonlocal count
            segment = segment.strip()
            if not segment:
                return
            row, payload = sample_row(segment, t_ns)
            if count == 0:
                out.write(json.dumps({
                    "kind": "hw",
                    "hw_model": payload.get("hw_model"),
                    "kern_osversion": payload.get("kern_osversion"),
                }) + "\n")
            out.write(json.dumps(row) + "\n")
            out.flush()
            count += 1

        # A blocking read cannot observe the stop flag or the deadline, so poll
        # the fd with a short timeout instead of reading straight through.
        while not stop["flag"] and (deadline is None or time.monotonic() < deadline):
            ready, _, _ = select.select([fd], [], [], 0.2)
            if not ready:
                continue
            try:
                chunk = os.read(fd, 65536)
            except InterruptedError:
                continue
            if not chunk:
                break
            t_ns = time.time_ns()
            buffer += chunk
            while b"\0" in buffer:
                segment, buffer = buffer.split(b"\0", 1)
                emit(segment, t_ns)
        stop_child(child)
        if count == 0 and child.returncode not in (0, -signal.SIGTERM, 1, -signal.SIGKILL):
            sys.exit("ane-powermetrics failed (rc=%s); is the sudoers entry installed?" % child.returncode)
        if buffer.strip() and child.returncode == 0:
            emit(buffer, time.time_ns())
    print("recorded %d samples -> %s" % (count, args.out), file=sys.stderr)


def cmd_mark(args):
    if not args.cmd:
        sys.exit("mark: give the command after --")
    t0 = time.time_ns()
    rc = subprocess.call(args.cmd)
    t1 = time.time_ns()
    with open(args.out, "a") as out:
        out.write(json.dumps({"label": args.label, "t0_ns": t0, "t1_ns": t1, "rc": rc, "cmd": args.cmd}) + "\n")
    sys.exit(rc)


def load_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def integrate(samples, intervals):
    rows = sorted((s for s in samples if "t_arrive_ns" in s), key=lambda s: s["t_arrive_ns"])
    # Tile the timeline from one arrival to the next with each sample's mean power. Arrival lags
    # the window end by the read latency (windows would overlap ~1 %), and powermetrics leaves
    # ~2 % gaps between windows; tiling removes both. A gap longer than one whole sample means
    # the sampler stalled, so it stays uncovered and the interval is flagged.
    windows = []
    prev = None
    for sample in rows:
        s1 = sample["t_arrive_ns"]
        s0 = s1 - sample["elapsed_ns"]
        if prev is not None and s0 - prev < sample["elapsed_ns"]:
            s0 = prev
        windows.append((s0, s1, sample))
        prev = s1
    by_label = {}
    for interval in intervals:
        t0, t1 = interval["t0_ns"], interval["t1_ns"]
        joules = {rail: 0.0 for rail in RAILS}
        joules_counter = {rail: 0.0 for rail in RAILS}
        covered = 0
        for s0, s1, sample in windows:
            overlap = min(t1, s1) - max(t0, s0)
            if overlap <= 0:
                continue
            covered += overlap
            for rail in RAILS:
                joules[rail] += sample[rail + "_mw"] * 1e-3 * overlap * 1e-9
                joules_counter[rail] += sample[rail + "_mj"] * 1e-3 * overlap / (s1 - s0)
        duration = (t1 - t0) * 1e-9
        record = {
            "label": interval["label"],
            "t0_ns": t0,
            "t1_ns": t1,
            "duration_s": duration,
            "rc": interval.get("rc"),
            "coverage": covered / (t1 - t0) if t1 > t0 else 0.0,
            "joules": joules,
            "joules_from_energy_counter": joules_counter,
            "mean_w": {rail: (joules[rail] / duration) if duration > 0 else 0.0 for rail in RAILS},
        }
        record["coverage_ok"] = record["coverage"] >= MIN_COVERAGE
        by_label.setdefault(interval["label"], []).append(record)
    return by_label


def apply_baseline(by_label, label):
    """Subtract the mean watts of `label`'s intervals from every interval.

    Adds `joules_above_baseline` per rail and returns the baseline mean watts.
    """
    baseline = by_label[label]
    total = sum(x["duration_s"] for x in baseline)
    watts = {rail: sum(x["joules"][rail] for x in baseline) / total for rail in RAILS}
    for records in by_label.values():
        for record in records:
            record["joules_above_baseline"] = {
                rail: record["joules"][rail] - watts[rail] * record["duration_s"]
                for rail in RAILS
            }
    return watts


def cmd_integrate(args):
    by_label = integrate(load_jsonl(args.samples), load_jsonl(args.intervals))
    if args.baseline and args.baseline not in by_label:
        sys.exit("baseline label %r not in intervals" % args.baseline)
    baseline_w = apply_baseline(by_label, args.baseline) if args.baseline else None
    summary = {
        "baseline_label": args.baseline,
        "baseline_mean_w": baseline_w,
        "intervals": by_label,
        "bad_coverage": [x["label"] for v in by_label.values() for x in v if not x["coverage_ok"]],
    }
    text = json.dumps(summary, indent=1)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
    print(text)
    if summary["bad_coverage"]:
        print("WARNING: sample coverage < %.0f%% for %s" % (MIN_COVERAGE * 100, summary["bad_coverage"]),
              file=sys.stderr)
        sys.exit(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record")
    record.add_argument("--interval-ms", type=int, default=100)
    record.add_argument("--seconds", type=float)
    record.add_argument("--out", required=True)
    record.set_defaults(fn=cmd_record)

    mark = sub.add_parser("mark")
    mark.add_argument("--out", required=True)
    mark.add_argument("--label", required=True)
    mark.add_argument("cmd", nargs=argparse.REMAINDER)
    mark.set_defaults(fn=cmd_mark)

    integration = sub.add_parser("integrate")
    integration.add_argument("samples")
    integration.add_argument("intervals")
    integration.add_argument("--baseline")
    integration.add_argument("--out")
    integration.set_defaults(fn=cmd_integrate)

    args = parser.parse_args()
    if args.command == "mark" and args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    args.fn(args)


if __name__ == "__main__":
    main()
