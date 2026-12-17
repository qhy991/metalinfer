"""Paired native Metal timings with the shared MetalInfer measurement guard."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from metalinfer import _measurement as ms

ROOT = Path(__file__).resolve().parents[1]
CACHE_CONTROL = "4a7d98f9a12cd536d3876e5f2056d93c888aaa20"
CLOCKS = {
    "encode": "Host wall time from command buffer creation through the last endEncoding",
    "wall": "Host wall time from command buffer creation through submit, wait and timestamp read",
    "gpu": "GPUStartTime to GPUEndTime for the same command buffer",
}


def revision() -> str:
    digest = hashlib.sha256(ms.source_digest().encode())
    for pattern in ("Cargo.toml", "Cargo.lock", "crates/*/Cargo.toml", "crates/*/src/**/*.rs",
                    "tools/bench_native.py", "tools/cache_lookup.rs"):
        for path in sorted(ROOT.glob(pattern)):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build(case: str) -> Path:
    out = subprocess.check_output(
        ["cargo", "build", "--release", "--locked", "-p", "metalinfer-bench", "--message-format=json"],
        cwd=ROOT, text=True)
    binary = None
    libraries = {}
    deps = set()
    for line in out.splitlines():
        entry = json.loads(line)
        name = entry.get("target", {}).get("name")
        if entry.get("executable") and name == "metalinfer-bench":
            binary = Path(entry["executable"])
        for file in entry.get("filenames", []):
            if file.endswith((".rlib", ".dylib")):
                deps.add(Path(file).parent)
                if name in ("metal", "metalinfer", "serde_json") and file.endswith(".rlib"):
                    libraries[name] = file
    if binary is None:
        raise RuntimeError("cargo did not produce metalinfer-bench")
    if case != "cache":
        return binary
    # Link the historical launcher against the same Rust libraries as the
    # candidate. No checkout, kernel copies or changes to the workspace.
    source = subprocess.check_output(
        ["git", "cat-file", "blob", f"{CACHE_CONTROL}:crates/metalinfer/src/launcher.rs"],
        cwd=ROOT, env=dict(os.environ, GIT_NO_LAZY_FETCH="1"))
    with tempfile.TemporaryDirectory(dir=binary.parent) as tmp:
        work = Path(tmp)
        (work / "baseline.rs").write_bytes(source)
        (work / "cache_lookup.rs").write_bytes((ROOT / "tools/cache_lookup.rs").read_bytes())
        extern = [arg for name, lib in libraries.items() for arg in ("--extern", f"{name}={lib}")]
        search = [arg for folder in sorted(deps) for arg in ("-L", f"dependency={folder}")]
        subprocess.run([os.environ.get("RUSTC", "rustc"), "--edition=2021", "-O",
                        *search, *extern, "cache_lookup.rs"],
                       cwd=work, check=True)
        binary = binary.with_name("metalinfer-cache-lookup")
        (work / "cache_lookup").replace(binary)
    return binary


def measure(binary: Path, version: str, case: str) -> list[dict]:
    samples = json.loads(subprocess.check_output([binary, f"{case}-samples"], text=True))
    arms = samples.pop("arms")
    if len(arms) != 2 or samples.pop("blocks") != 40 or any(len(a) != 40 for a in arms):
        raise RuntimeError("missing paired samples")
    if not samples.get("architecture") or not samples.get("device"):
        raise RuntimeError("missing Metal device information")
    if case == "cache":
        clocks = {"cache": ("Host wall time for 2048 Launcher::compile hits alternating two expert specs. "
                            "Includes dropping each returned launch. Excludes compiling pipelines, "
                            "allocating tensors, encoding and GPU work.")}
        samples["control_revision"] = CACHE_CONTROL
        parity = "Both cached launches produced bit-identical, finite nonzero BF16 outputs before timing"
        candidate = "specialization lookup and exact signature check"
        baseline = "rebuild the wrapper and hash the generated source"
    elif case == "shared":
        clocks = {"prepare": ("Host wall time to prepare all projections from the same resident BF16 "
                              "matrices, including allocation, encoding, submission and synchronization. "
                              "Excludes upload, projection evaluation and release of prepared objects.")}
        candidate = "SharedBf16::prepare_many with byte descriptors and retained sources"
        baseline = "PreparedBf16::prepare_many with independent compact fallback banks"
        parity = ("All encoded bytes, raw group markers and source bindings checked against the "
                  "independent GPU preparation, which also matched host preparation")
    elif case == "prepare":
        clocks = {"prepare": ("Host wall time to produce all four Metal bindings for each pair, "
                              "including allocation and synchronization. Both arms start with the "
                              "same weights already resident in their native format. Excludes source "
                              "upload, compilation, inference and release of the resulting buffers.")}
        parity = "All descriptors, raw BF16 groups, sign and mantissa bytes and exponent offsets match"
        candidate = "PreparedBf16::prepare_many from loaded Metal tensors"
        baseline = "LosslessBf16::new and upload from loaded host weights"
    else:
        clocks = {clock: boundary + ". Mean us per buffer, excluding compilation and tensor allocation."
                  for clock, boundary in CLOCKS.items()}
        if case == "bindings":
            parity = "Both output banks match bit for bit, including BF16 history and FP32 recurrent state"
            candidate = "one serial encoder with prevalidated buffer lists"
            baseline = "one serial encoder with per-dispatch checks and individual buffer bindings"
        else:
            parity = "Final sums and normalized BF16 outputs match bit for bit"
            candidate = "one serial encoder per command buffer"
            baseline = "one serial encoder per dispatch"
    results = []
    for clock, boundary in clocks.items():
        result = dict(samples, kernel=f"native_{case}_{clock}" if clock in CLOCKS else f"native_{case}",
                      backend="native_metal", rust_version=version,
                      os=f"{platform.system()} {platform.mac_ver()[0]}", parity=parity,
                      candidate=candidate, baseline=baseline, boundary=boundary)
        result.update(ms.summarize(*([x[clock] for x in arm] for arm in arms)))
        results.append(result)
    return results


def report(data: dict, case: str) -> str:
    first = data["results"][0]
    shape = first["shape"]
    if case == "cache":
        title = "Native Metal pipeline cache hits"
        description = [
            f"Each arm resolves {shape['lookups']} cached launches, alternating block FP8 SwiGLU and down.",
            "The caller reuses the same two specs and buffers with eight rows, eight routes,",
            "2048 input columns and 512 intermediate columns. No model inference is timed.",
            f"The baseline uses the launcher from `{CACHE_CONTROL}` with the current wrapper.",
            "The candidate checks the full source and binding signature in a specialization bucket.",
        ]
    elif case in ("prepare", "shared"):
        title = "Native Metal BF16 preparation" + (" with shared weights" if case == "shared" else "")
        storage = (f"The candidate retains {shape['packed_nbytes']} additional bytes and the "
                   f"baseline {shape['reference_nbytes']} bytes, excluding original weights. "
                   "Only the candidate requires those matrices to remain frozen and resident."
                   if case == "shared" else f"Both arms retain {shape['packed_nbytes']} bytes.")
        description = [
            f"Each call prepares {shape['pairs']} synthetic gate and up pairs with "
            f"shape [{shape['outputs']}, {shape['width']}].",
            f"One in every {shape['raw_group_interval']} groups uses raw BF16. "
            f"{storage}",
            f"The baseline uses {first['baseline']}. The candidate uses {first['candidate']}.",
        ]
    elif case == "bindings":
        title = "Native Metal buffer bindings for Gated DeltaNet"
        description = [
            f"Each command buffer runs {shape['dispatches']} dependent BF16 Gated DeltaNet decode steps",
            f"on {shape['heads']} heads of width {shape['width']}, with {shape['inputs']} inputs and "
            f"{shape['outputs']} outputs per dispatch.",
            "Both arms start from the same synthetic inputs and alternate two state buffers.",
            f"The baseline uses {first['baseline']}. The candidate uses {first['candidate']}.",
            "The candidate calls Launch::bind once per fixed dispatch before timing.",
        ]
    else:
        title = "Native Metal command encoding"
        description = [
            f"Each buffer runs {shape['stages']} dependent BF16 add and RMSNorm stages at width {shape['width']}.",
            "Both arms use the same compiled launches and tensors. "
            f"The baseline uses {first['baseline']}. The candidate uses {first['candidate']}.",
        ]
    lines = [f"# {title}", "",
             f"{first['device']} (`{first['architecture']}`), {first['os']}, {first['rust_version']}.",
             *description, f"Each arm averages {first['inner_repeats']} calls per pair. {first['parity']}.",
             "", f"[Raw samples](native_{case}.json) · source SHA-256 `{data['source_sha256']}`.",
             "", "| Clock | Baseline µs | Candidate µs | Median change | Wins | Decision |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for r in data["results"]:
        lines.append(f"| {r['kernel'].removeprefix(f'native_{case}_').removeprefix('native_')} | {r['baseline_stats']['median_us']:.2f} "
                     f"| {r['candidate_stats']['median_us']:.2f} | {r['median_delta_pct']:+.2f}% "
                     f"| {r['wins']}/{r['blocks']} | {r['recommendation']} |")
    lines.extend(["", *(f"- {r['boundary']}" for r in data["results"]), ""])
    return "\n".join(lines)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=("batch", "bindings", "prepare", "shared", "cache"), default="batch")
    cli.add_argument("--lock", type=Path, default=Path(ms.DEFAULT_LOCK))
    cli.add_argument("--save-dir", type=Path)
    args = cli.parse_args()
    try:
        rev = revision()
        binary = build(args.case)
        executable = hashlib.sha256(binary.read_bytes()).hexdigest()
        version = subprocess.check_output([os.environ.get("RUSTC", "rustc"), "--version"], text=True).strip()
        with ms.metal_locks(args.lock) as locks:
            ms.wait_for_idle()
            results = ms.checked_series(lambda: measure(binary, version, args.case), rev, digest=revision)
            if hashlib.sha256(binary.read_bytes()).hexdigest() != executable:
                raise RuntimeError("benchmark binary changed")
        data = dict(schema="metalinfer-native.v1", results=results, source_sha256=rev,
                    executable_sha256=executable, locks=locks, measured_utc=results[0]["timestamp_utc"])
        markdown = report(data, args.case)
        print(markdown)
        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            (args.save_dir / f"native_{args.case}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            (args.save_dir / f"native_{args.case}.md").write_text(markdown)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        cli.exit(1, f"Discarded benchmark · {exc}\n")


if __name__ == "__main__":
    main()
