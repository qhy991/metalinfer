"""Shared paired wall-clock measurements. This module imports no GPU backend."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
from threading import Event
import time
from typing import Callable

from . import device
from ._paths import kernels_root


DEFAULT_LOCK = "/tmp/enginetailor-metal.lock"


@contextmanager
def exclusive_lock(path: Path):
    """Acquire one lock immediately or raise BlockingIOError."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextmanager
def metal_locks(lock: Path | str):
    paths = [Path(lock), Path("~/.cache/enginetailor/metal-measure.lock")]
    home = Path.home().resolve()
    with ExitStack() as stack:
        resolved = dict.fromkeys(p.expanduser().resolve() for p in paths)
        # Other local tools can request these two locks in reverse order.
        # Never wait for one while holding the other.
        while True:
            try:
                for path in resolved:
                    stack.enter_context(exclusive_lock(path))
                break
            except BlockingIOError:
                stack.close()
                time.sleep(0.25)
        yield [str(Path("~") / p.relative_to(home)) if p.is_relative_to(home) else str(p)
               for p in resolved]


def source_digest() -> str:
    digest = hashlib.sha256()
    for root, patterns in ((Path(__file__).parent, ("*.py", "torch/*.py")),
                           (kernels_root(), ("gpu/*.metal", "include/*.h", "projections.json"))):
        for pattern in patterns:
            for path in sorted(root.glob(pattern)):
                digest.update(str(path.relative_to(root)).encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def gpu_utilization() -> list[int]:
    raw = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], text=True)
    return [int(v) for v in re.findall(r'"Device Utilization %"\s*=\s*(\d+)', raw)]


def _check_workloads() -> None:
    commands = subprocess.check_output(["ps", "-Ao", "pid=,comm="], text=True)
    relative = []
    for line in commands.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            continue
        pid, command = fields
        name = command.rsplit("/", 1)[-1].lower()
        if "apxel/runs/" in command.lower() or any(
            marker in name for marker in
            ("metalinfer-bench", "apxinf", "engine-tailor", "mlx_lm", "llama-bench", "powermetrics")
        ):
            raise RuntimeError(f"active workload: {command}")
        if pid.isdecimal() and command.startswith(("./", "../")):
            relative.append(pid)
    if relative:
        # macOS ps can report just ./before or ./after. Resolve only the
        # working directories of relative commands, without reading argv.
        result = subprocess.run(
            ["lsof", "-n", "-a", "-p", ",".join(relative), "-d", "cwd", "-Fn"],
            capture_output=True, text=True, check=False,
        )
        if "apxel/runs/" in result.stdout.lower():
            raise RuntimeError("active workload: relative command in apxel/runs/")


def check_idle() -> None:
    _check_workloads()
    for _ in range(3):
        values = gpu_utilization()
        if not values or max(values) > 2:
            raise RuntimeError("cannot confirm idle GPU, retry when Metal is idle")
        time.sleep(0.15)


def wait_for_idle() -> None:
    # Only before a run. Never retry a failed post-measurement check.
    deadline = time.monotonic() + 15
    while True:
        try:
            check_idle()
            return
        except RuntimeError as exc:
            if "idle GPU" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.4)


def recommend(result: dict) -> str:
    """Require at least 75% paired wins and 5% lower median latency."""
    a, b = result["candidate_us"], result["baseline_us"]
    for label, left, right in (("candidate", a, b), ("baseline", b, a)):
        if (sum(x < y for x, y in zip(left, right)) >= 0.75 * len(left)
                and statistics.median(left) <= 0.95 * statistics.median(right)):
            return label
    return "inconclusive"


def check_samples(result: dict) -> None:
    for key in ("candidate_us", "baseline_us"):
        times = result[key]
        if len(times) != result["blocks"] or not times or not all(math.isfinite(t) and t > 0 for t in times):
            raise RuntimeError(f"invalid or missing samples in {key}")
        # Detect both isolated stalls and a sustained change in latency.
        windows = [statistics.median(times[i:i + 8]) for i in range(0, len(times), 8)]
        peak_ratio = max(times) / statistics.median(times)
        window_ratio = max(windows) / min(windows)
        if peak_ratio > 1.5 or window_ratio > 1.15:
            raise RuntimeError(
                f"unstable latency in {key}, discarding all pairs "
                f"(peak / median {peak_ratio:.2f}, window ratio {window_ratio:.2f})"
            )


def checked_series(measure: Callable[[], list[dict]], revision: str,
                   *, digest: Callable[[], str] | None = None) -> list[dict]:
    """Reject the whole run if any clock or workload in the run is unstable."""
    wait_for_idle()
    results = measure()
    if not results:
        raise RuntimeError("no timing series")
    for result in results:
        check_samples(result)
    # Let the ioreg sampling window clear our own GPU work.
    gpu_utilization()
    time.sleep(1.5)
    check_idle()
    if revision != (digest or source_digest)():
        raise RuntimeError("source changed during timing")
    stamp = datetime.now(timezone.utc).isoformat()
    for result in results:
        result.update(source_sha256=revision, timestamp_utc=stamp,
                      order="alternating AB and BA", recommendation=recommend(result))
    return results


def checked_run(measure: Callable[[], dict], revision: str) -> dict:
    """Check for competing processes during long in-process Python measurements.

    Native benchmarks call checked_series directly because the measured
    child process is itself a Metal workload. GPU utilization is meaningful
    only before and after each series.
    """
    def monitored():
        done = Event()

        def watch():
            while not done.wait(1.0):
                _check_workloads()

        with ThreadPoolExecutor(max_workers=1) as pool:
            monitor = pool.submit(watch)
            try:
                result = measure()
            finally:
                done.set()
            monitor.result()
        return [result]

    return checked_series(monitored, revision)[0]


def summarize(candidate: list[float], baseline: list[float]) -> dict:
    def stats(xs):
        return {
            "mean_us": round(statistics.mean(xs), 3),
            "median_us": round(statistics.median(xs), 3),
            "stdev_us": round(statistics.stdev(xs), 3),
            "min_us": round(min(xs), 3),
            "max_us": round(max(xs), 3),
        }

    # Every published statistic is reproducible from the recorded samples.
    a, b = ([round(t, 4) for t in arm] for arm in (candidate, baseline))
    sc, sb = stats(a), stats(b)
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    sd = statistics.stdev(diffs)
    return {
        "blocks": len(a),
        "candidate_stats": sc,
        "baseline_stats": sb,
        "wins": sum(d > 0 for d in diffs),
        "mean_delta_pct": round((sc["mean_us"] / sb["mean_us"] - 1) * 100, 2),
        "median_delta_pct": round((sc["median_us"] / sb["median_us"] - 1) * 100, 2),
        "paired_t": round(statistics.mean(diffs) / (sd / math.sqrt(len(diffs))), 2) if sd else None,
        "candidate_us": a,
        "baseline_us": b,
    }


def paired_abba(name, shape, candidate_desc, baseline_desc, candidate_fn, baseline_fn, parity_fn,
                *, backend: str, version: str, evaluate: Callable, blocks: int = 40, inner: int = 16,
                warmup: int = 6, host_results: bool = False) -> dict:
    """Use mx.eval on a queue of lazy results or synchronize eager PyTorch MPS."""
    if blocks < 2 or inner < 1:
        raise ValueError("expected at least two paired blocks and a positive queue depth")
    torch = backend == "torch_mps"

    def run(fn, count):
        if host_results or torch:
            for _ in range(count):
                fn()
            if torch:
                evaluate()
        else:
            evaluate(*(fn() for _ in range(count)))

    arms = (candidate_fn, baseline_fn)
    for _ in range(warmup):
        for fn in arms:
            run(fn, 1)

    parity = parity_fn()
    if torch:
        evaluate()
    # A reference used only in the gate may trigger compilation. Rewarm
    # at the actual queue depth so the first pairs see a steady GPU clock.
    queued = 0
    if inner > 1 and not host_results:
        until = time.perf_counter() + 0.5
        while time.perf_counter() < until:
            for fn in arms:
                run(fn, inner)
            queued += 1

    times = ([], [])
    for block in range(blocks):
        for arm in ((0, 1) if block % 2 == 0 else (1, 0)):
            if torch:
                evaluate()
            start = time.perf_counter_ns()
            run(arms[arm], inner)
            times[arm].append((time.perf_counter_ns() - start) / (1000 * inner))

    sync = "torch.mps.synchronize" if torch else "mx.eval"
    if host_results:
        boundary = "End-to-end sampling wall time per call returning host token IDs (us), excluding warmup"
    else:
        boundary = (f"Host wall time including dispatch, temporary allocations and {sync} over "
                    f"{inner} queued calls, amortized per call (us). Compilation and warmup excluded.")
    return {
        "kernel": name, "device": device.device_name(), "architecture": device.architecture(),
        "os": f"{platform.system()} {platform.mac_ver()[0]}",
        **({"backend": backend, "torch_version": str(version)} if torch else {"mlx_version": version}),
        "boundary": boundary, "shape": shape, "candidate": candidate_desc, "baseline": baseline_desc,
        "parity": parity, "inner_repeats": inner, "warmups_per_arm": warmup,
        "queued_warmups_per_arm": queued, **summarize(*times),
    }


def check_request_phases(result: dict) -> None:
    """Validate per-request clocks against the corresponding complete calls."""
    first, emission = (result["phases"][key] for key in ("first_id_us", "emission_us"))
    if result["generated_ids"] < 2:
        raise ValueError("emission timing needs at least two returned IDs")
    for values in (first, emission):
        check_samples(dict(blocks=result["blocks"], candidate_us=values["candidate"], baseline_us=values["baseline"]))
    for arm in ("baseline", "candidate"):
        if any(a + b > total for a, b, total in zip(first[arm], emission[arm], result[arm + "_us"], strict=True)):
            raise ValueError(f"{arm} request phases exceed total time")


def render_md(r: dict) -> str:
    stack = f"PyTorch MPS `{r['torch_version']}`" if "torch_version" in r else f"MLX `{r['mlx_version']}`"
    lines = [
        f"# {r['kernel']} paired receipt", "",
        f"{r['candidate']} against {r['baseline']}.", "",
        f"- {r['device']} (`{r['architecture']}`), {r['os']}, {stack}",
        f"- Shape `{r['shape']}`",
        f"- {r['boundary']}",
        f"- {r['blocks']} pairs, alternating AB and BA order",
        f"- {r['parity']}", "",
        f"[Raw paired samples]({r['kernel']}.json) · source SHA-256 `{r['source_sha256']}`.", "",
        "| Arm | Mean (µs) | Median (µs) | Std dev (µs) | Min (µs) | Max (µs) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("candidate", "baseline"):
        values = r[arm + "_stats"]
        cells = [f"{values[key + '_us']:.2f}" for key in ("mean", "median", "stdev", "min", "max")]
        lines.append(f"| {arm.capitalize()} | " + " | ".join(cells) + " |")
    lines.extend(["", f"Candidate wins `{r['wins']}/{r['blocks']}` pairs. "
                      f"Median change `{r['median_delta_pct']:+.2f}%`. "
                      f"Recommendation `{r['recommendation']}`.", ""])
    if "phases" in r:
        lines.extend([
            "Time to first ID starts before encoding. Emission spans the remaining "
            "IDs through iterator exhaustion. Final synchronization and text decoding "
            "count only toward total time. Values are medians (min to max).", "",
            "| Arm | First ID (ms) | Subsequent IDs (tokens/s) |",
            "| --- | ---: | ---: |",
        ])
        for arm in ("baseline", "candidate"):
            first = [x / 1000 for x in r["phases"]["first_id_us"][arm]]
            rate = [(r["generated_ids"] - 1) * 1e6 / x for x in r["phases"]["emission_us"][arm]]
            cells = [f"{statistics.median(v):.2f} ({min(v):.2f} to {max(v):.2f})" for v in (first, rate)]
            lines.append(f"| {arm.capitalize()} | " + " | ".join(cells) + " |")
        lines.append("")
    if r.get("scope"):
        lines.extend([r["scope"], "", "The JSON includes the harness and checkpoint digests.", ""])
    return "\n".join(lines)


def write_receipt(directory: Path, result: dict) -> None:
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    markdown = render_md(result)
    directory.mkdir(parents=True, exist_ok=True)
    name = result["kernel"]
    (directory / f"{name}.json").write_text(payload, encoding="utf-8")
    (directory / f"{name}.md").write_text(markdown, encoding="utf-8")


def benchmark_main(benchmarks: dict, label: str) -> int:
    parser = argparse.ArgumentParser(description=f"Paired MetalInfer measurements against {label}")
    parser.add_argument("--op", default="all", choices=["all", *benchmarks])
    parser.add_argument("--blocks", type=int, default=40, help="Paired AB/BA blocks (default 40)")
    parser.add_argument("--save-dir", type=Path, help="Directory to write JSON and Markdown receipts")
    parser.add_argument("--lock", type=Path, default=Path(DEFAULT_LOCK), help="Shared Metal lock file")
    args = parser.parse_args()
    if not __debug__:
        parser.error("these benchmarks require assertions for parity checks")
    if args.blocks < 2:
        parser.error("--blocks must be at least 2")
    names = list(benchmarks) if args.op == "all" else [args.op]
    try:
        with metal_locks(args.lock) as locks:
            revision = source_digest()
            print(f"MetalInfer vs {label} on {device.device_name()} ({device.architecture()})")
            for name in names:
                result = checked_run(lambda: benchmarks[name](args.blocks), revision)
                result["locks"] = locks
                a, b = result["candidate_stats"], result["baseline_stats"]
                print(f"{result['kernel']} · {a['median_us']:.2f} vs {b['median_us']:.2f} µs · "
                      f"{result['median_delta_pct']:+.2f}% · {result['wins']}/{args.blocks} wins")
                if args.save_dir:
                    write_receipt(args.save_dir, result)
    except (AssertionError, RuntimeError, ValueError, OSError) as exc:
        print(f"Discarded benchmark · {exc}")
        return 1
    return 0
