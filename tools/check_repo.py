#!/usr/bin/env python3
"""Repository integrity gate for MetalInfer (pure-CPU, runnable in CI).

Verifies:
1. Every `.metal` file under `kernels/{gpu,ane}` is non-empty, non-truncated,
   has balanced braces, and is indexed in `kernels/gpu/README.md` or `evidence/ane.md`.
2. Every `evidence/receipts/*_vs_mlx.json` and `*_vs_torch_mps.json` has a matching
   `.md` and valid paired AB/BA schema.
   The tuning, native and checkpoint series also pass stability and recommendation
   checks. Checkpoint table medians and win counts agree with their linked JSON.
3. Every `evidence/receipts/*-power*.json` has `"valid": true` and valid schema.
4. `assets/bench-vs-mlx-{light,dark}.svg` and `assets/bench-vs-torch-mps-{light,dark}.svg`
   match `tools/generate_bench_charts.py` output.
5. `NOTICE` and `LICENSE` exist and are non-empty.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "python"))

import generate_bench_charts  # noqa: E402
from metalinfer import _measurement as measurement  # noqa: E402


def check_shaders(errors: list[str]) -> tuple[int, int]:
    gpu_readme = (ROOT / "kernels" / "gpu" / "README.md").read_text(encoding="utf-8")
    ane_doc = (ROOT / "evidence" / "ane.md").read_text(encoding="utf-8")

    gpu_files = sorted((ROOT / "kernels" / "gpu").glob("*.metal"))
    ane_files = sorted((ROOT / "kernels" / "ane").glob("*.metal"))
    if not gpu_files:
        errors.append("no GPU .metal files found")
    catalog = re.findall(r"^\| `([^`]+\.metal)`", gpu_readme, re.MULTILINE)
    if sorted(catalog) != [p.name for p in gpu_files]:
        errors.append("kernels/gpu/README.md: list every existing GPU shader exactly once")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    badge = f"shaders-{len(gpu_files)}%20GPU%20%2B%20{len(ane_files)}%20ANE"
    if (badge not in readme or any(int(n) != len(gpu_files) for n in
            re.findall(r"(\d+) GPU (?:`\.metal` shaders|MSL kernel bodies)", readme))):
        errors.append("README.md: shader badge or count differs from kernel inventory")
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


def check_series(result: dict, *, qualified: bool) -> dict:
    """Recompute summaries from the raw pairs without importing a GPU backend."""
    version = {"torch_mps": "torch_version", "native_metal": "rust_version"}
    for key in ("kernel", "device", "architecture", "os", "boundary", "shape", "parity",
                version.get(result.get("backend"), "mlx_version")):
        if not result.get(key):
            raise ValueError(f"missing {key}")
    count = result["blocks"]
    if not isinstance(count, int) or count < (40 if qualified else 20):
        raise ValueError(f"insufficient block count {count}")
    a, b = result["candidate_us"], result["baseline_us"]
    if len(a) != count or len(b) != count or not all(math.isfinite(x) and x > 0 for x in a + b):
        raise ValueError("invalid raw paired timings")
    if qualified:
        measurement.check_samples(result)
        if result.get("recommendation") != measurement.recommend(result):
            raise ValueError("recommendation does not match paired wins and medians")
    summary = measurement.summarize(a, b)
    if result["wins"] != summary["wins"]:
        raise ValueError("incorrect paired win count")
    # Older receipts rounded the samples after computing their summaries.
    for key in ("candidate_stats", "baseline_stats"):
        for metric, value in summary[key].items():
            if not math.isclose(result[key][metric], value, abs_tol=0.00101):
                raise ValueError(f"incorrect {key}.{metric}")
    for key in ("median_delta_pct", "mean_delta_pct"):
        if not math.isclose(result[key], summary[key], abs_tol=0.0101):
            raise ValueError(f"incorrect {key}")
    return summary


def check_digest(value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("missing or invalid SHA-256")


def check_locks(data: dict) -> None:
    locks = data.get("locks")
    if (not isinstance(locks, list) or len(locks) != 2
            or not all(isinstance(lock, str) and lock for lock in locks) or locks[0] == locks[1]):
        raise ValueError("missing shared or per-user Metal lock")


def check_tuning(data: dict) -> None:
    """Each published profile must identify one environment and one source."""
    check_locks(data)
    seen = set()
    environment = None
    for row in data["results"]:
        # The earliest profiles only recorded the digest once, on the profile.
        if row.get("source_sha256", data["source_sha256"]) != data["source_sha256"]:
            raise ValueError("mixed sources in tuning profile")
        current = tuple(row[k] for k in ("architecture", "device", "mlx_version", "os"))
        if environment is not None and current != environment:
            raise ValueError("mixed environments in tuning profile")
        environment = current
        if row["kernel"] in seen:
            raise ValueError("duplicate tuning case")
        seen.add(row["kernel"])


def check_native(name: str, data: dict) -> None:
    check_locks(data)
    check_digest(data["executable_sha256"])
    if name in ("native_batch", "native_bindings"):
        expected = [f"{name}_{clock}" for clock in ("encode", "wall", "gpu")]
    elif name in ("native_prepare", "native_shared", "native_cache"):
        expected = [name]
    else:
        raise ValueError("unknown native timing case")
    results = data["results"]
    if [r["kernel"] for r in results] != expected:
        raise ValueError("incorrect native timing clocks")
    for row in results:
        if (row.get("backend") != "native_metal" or row["source_sha256"] != data["source_sha256"]
                or row["timestamp_utc"] != data["measured_utc"] or row["blocks"] != 40
                or row["order"] != "alternating AB and BA"):
            raise ValueError("inconsistent native timing metadata")
        if len(results) > 1 and any(row[key] != results[0][key] for key in (
                "device", "architecture", "os", "rust_version", "shape", "inner_repeats", "warmups_per_arm")):
            raise ValueError("native timing clocks describe different runs")
    row = results[0]
    if name == "native_shared":
        shape = row["shape"]
        groups_per_matrix = 3584 * 1024 // 128
        groups = 8 * groups_per_matrix
        raw_groups = 8 * ((groups_per_matrix + 96) // 97)
        if (row["inner_repeats"] != 3 or shape.get("dtype") != "BF16"
                or (shape["width"], shape["outputs"], shape["pairs"]) != (1024, 3584, 4)
                or shape["raw_group_interval"] != 97 or shape["packed_nbytes"] != groups * 193
                or shape["reference_nbytes"] != groups * 196 + raw_groups * 256):
            raise ValueError("invalid native shared projection dimensions or storage")
    if name == "native_cache":
        if (not re.fullmatch(r"[0-9a-f]{40}", row.get("control_revision", ""))
                or row["shape"] != dict(lookups=2048, rows=8, top_k=8, width=2048, hidden=512)):
            raise ValueError("invalid native cache control or shape")
    if name == "native_bindings":
        if row["inner_repeats"] != 12 or row["shape"] != dict(
                dispatches=64, heads=16, inputs=11, outputs=3, width=128):
            raise ValueError("invalid native binding benchmark shape or repeats")


_SAMPLED_REQUESTS = {"sampled_optimized", "nucleus_optimized"}
_SHARED_BF16_CASES = {"shared_prepare", "shared_warm", "shared_once"}
_PACKED_CASES = {"packed", "packed_stock", "packed_once", "packed_logits",
                 "packed_dense", "pack_prepare", *_SHARED_BF16_CASES}


def _uses_pack(data: dict) -> bool:
    return data.get("case") in _PACKED_CASES or (data.get("case") in _SAMPLED_REQUESTS and data["pack"])


def _uses_prefix(data: dict) -> bool:
    return (data.get("case") in ("prefix", "prefix_extend")
            or (data.get("case") in _SAMPLED_REQUESTS and data["reuse_prefix"]))


def check_checkpoint(path: Path, data: dict) -> None:
    if data["kernel"] != path.stem or data["failures"] or not data["timestamp_utc"]:
        raise ValueError("inconsistent checkpoint metadata")
    for field in ("harness_sha256", "guard_sha256"):
        check_digest(data[field])
    if not data["checkpoint_sha256"]:
        raise ValueError("missing checkpoint digests")
    for digest in data["checkpoint_sha256"].values():
        check_digest(digest)
    if "phases" in data or "prompt_sha256" in data or re.search(r"_text[0-9a-f]{12}(?:_|$)", data["kernel"]):
        check_digest(data["prompt_sha256"])
        if (f"_text{data['prompt_sha256'][:12]}" not in data["kernel"]
                or "tokenizer.json" not in data["checkpoint_sha256"] or not data["tokenizers_version"]):
            raise ValueError("missing text request identity")
        measurement.check_request_phases(data)
    suffix = re.search(r"_w([0-9a-f]{12})$", data["kernel"])
    if suffix:
        manifest = json.dumps(data["checkpoint_sha256"], sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(manifest).hexdigest()[:12] != suffix[1]:
            raise ValueError("invalid checkpoint weight ID")
    if data.get("case") == "gates_request":
        if any(type(data.get(k)) is not int or data[k] < 1
               for k in ("inline_gate_layers", "prompt_length", "generated_ids")):
            raise ValueError("invalid inline gate request")
    if data["order"] != "alternating AB and BA" or data["blocks"] != 40:
        raise ValueError("expected 40 alternating AB and BA pairs")
    check_locks(data)
    if data["kernel"].startswith("qwen3_5_q4g64_") or "projection_format" in data:
        fmt = data.get("projection_format")
        if (not isinstance(fmt, dict)
                or any(type(fmt.get(key)) is not int or fmt[key] <= 0
                       for key in ("bits", "group_size", "key_heads", "value_heads"))
                or not isinstance(fmt.get("mode"), str) or not fmt["mode"]
                or fmt["value_heads"] % fmt["key_heads"]
                or f"_q{fmt['bits']}g{fmt['group_size']}_" not in data["kernel"]
                or (data["kernel"].startswith("qwen3_5_q4g64_")
                    and (fmt["mode"], fmt["key_heads"], fmt["value_heads"]) != ("affine", 16, 32))):
            raise ValueError("invalid quantized projection format")
    nucleus = data.get("case") in ("nucleus", "nucleus_request", "nucleus_optimized")
    if nucleus:
        if (type(data.get("vocab")) is not int or not 1 < data["vocab"] <= 262144
                or data.get("logprob_dtype") != "bfloat16"
                or data.get("base_pos") != data.get("prompt_length") or data["prompt_length"] < 1
                or (data.get("seed"), data.get("temperature"), data.get("top_k", 0), data.get("top_p"))
                != (42, 1.0, None, 0.95)
                or type(data.get("generated_ids")) is not int or data["generated_ids"] < 0
                or (data["generated_ids"] == 0) != (data["case"] == "nucleus")):
            raise ValueError("inconsistent nucleus sampling settings")
    if data.get("case") in ("sampled", "sampled_optimized"):
        # Original isolated requests predate the explicit sampler fields.
        variant = re.search(r"_k(\d+)_p(\d+)(?:_|$)", data["kernel"])
        if variant or "top_k" in data or data["case"] == "sampled_optimized":
            k, p = (int(variant[1]), int(variant[2]) / 100) if variant else (20, 0.95)
            if (k not in (20, 40, 50, 64) or p not in (0.9, 0.95, 1.0)
                    or (data.get("seed"), data.get("temperature"), data.get("top_k"), data.get("top_p"))
                    != (42, 0.6, k, p) or data.get("base_pos") != data["prompt_length"]
                    or data["generated_ids"] < 1
                    or (variant and (data.get("sampler_dtype") != "float32" or data.get("vocab", 0) < k))):
                raise ValueError("inconsistent bounded sampling settings")
    if data.get("case") in _SAMPLED_REQUESTS:
        if (type(data["pack"]) is not bool or type(data["reuse_prefix"]) is not bool
                or data["generated_ids"] < 1 or data["base_pos"] != data["prompt_length"]
                or data["pack"] != ("packed_nbytes" in data)
                or data["reuse_prefix"] != ("prefix_length" in data)):
            raise ValueError("inconsistent optimized sampling settings")
    if _uses_prefix(data):
        if not 0 < data["prefix_length"] < data["prompt_length"] or data["prefix_nbytes"] <= 0:
            raise ValueError("invalid shared prefix length or cache size")
    if _uses_pack(data):
        size, peak = data.get("packed_nbytes"), data.get("pack_peak_nbytes")
        if type(size) is not int or type(peak) is not int or not 0 < size <= peak:
            raise ValueError("invalid packed storage or preparation peak")
        if data["case"] in _SHARED_BF16_CASES:
            groups, remainder = divmod(size, 193)
            if remainder or data["schema"] != "metalinfer-mlx-lm.v1":
                raise ValueError("invalid shared BF16 projection size")
            if data["case"] != "shared_once":
                compact, control_peak = data.get("compact_nbytes"), data.get("compact_peak_nbytes")
                if (type(compact) is not int or type(control_peak) is not int or control_peak < compact
                        or not groups * 196 < compact <= groups * 452 or (compact - groups * 196) % 256):
                    raise ValueError("invalid independent BF16 control storage")
            if data["case"] == "shared_prepare":
                if (type(data.get("projections")) is not int or not 1 <= data["projections"] <= groups
                        or data["generated_ids"] != 0 or data["prompt_length"] != 0):
                    raise ValueError("invalid shared BF16 preparation measurement")
            elif data["prompt_length"] < 1 or data["generated_ids"] < 1:
                raise ValueError("invalid shared BF16 request length")
        elif data["case"] == "pack_prepare":
            if (type(data["projections"]) is not int or data["projections"] < 1
                    or type(data["sequential_peak_nbytes"]) is not int or data["sequential_peak_nbytes"] < size
                    or data["generated_ids"] != 0 or data["prompt_length"] != 0):
                raise ValueError("invalid batch preparation measurement")
        elif data["case"] == "packed_logits":
            if any(type(data[k]) is not int or data[k] <= 0 for k in ("hidden_size", "vocab")):
                raise ValueError("invalid packed projection shape")
            if data["hidden_size"] % 128 or data["generated_ids"] != 0:
                raise ValueError("invalid packed logits measurement")
        elif data["case"] == "packed_dense":
            if min(data["hidden_size"], data["intermediate_size"], data["layers"]) < 1 or data["hidden_size"] % 128:
                raise ValueError("invalid packed dense layer shape")
        elif data["generated_ids"] < 1:
            raise ValueError("invalid packed request length")
    if data.get("case") == "fp8_decode" or "_block_fp8" in data["kernel"] and "_vector_vs_" in data["kernel"]:
        if (data.get("case") != "fp8_decode" or data["schema"] != "metalinfer-qwen4.v1"
                or not data["kernel"].endswith("_vector_vs_scalar")
                or data.get("vectorized") is not True or data.get("baseline_vectorized") is not False
                or data["routing"] not in ("direct", "shared")
                or any(type(data[k]) is not int or data[k] <= 0 for k in ("rows", "top_k", "experts", "layers"))
                or data["top_k"] > data["experts"] or len(data["routes"]) != data["layers"]):
            raise ValueError("invalid FP8 decode comparison")
        for layer, route in data["routes"].items():
            ids = route["expert_ids"]
            if (len(ids) != data["rows"] or any(len(row) != data["top_k"] for row in ids)
                    or any(type(i) is not int or not 0 <= i < data["experts"] for row in ids for i in row)
                    or sorted({i for row in ids for i in row}) != route["active_experts"]
                    or data["layers"] > 1 and f"layer_{layer}" not in data["checkpoint_sha256"]):
                raise ValueError("invalid FP8 expert route or weight digest")
    if data.get("case") == "routed":
        layers = data.get("layers", [data.get("layer")])
        fp8_sweep = data.get("schema") == "metalinfer-qwen4.v1" and "layers" in data
        vectorized = data["kernel"].endswith(("_vector_vs_scalar", "_vector_vs_direct"))
        if (vectorized != ("vectorized" in data) or vectorized != ("baseline_vectorized" in data)
                or (vectorized and (data["schema"] != "metalinfer-qwen4.v1" or data["vectorized"] is not True
                                    or data["baseline_vectorized"] is not False))):
            raise ValueError("invalid routed expert decoding")
        if (("reference_expansion" in data) != fp8_sweep
                or fp8_sweep and (data["reference_expansion"] != "selected_for_parity"
                                  or not (vectorized or data.get("baseline_routing") == "direct"))):
            raise ValueError("invalid routed expert reference expansion")
        if (not isinstance(layers, list) or not layers or ("layers" in data and "layer" in data)
                or any(type(i) is not int or i < 0 or f"layer_{i}" not in data["checkpoint_sha256"]
                       for i in layers)
                or len(set(layers)) != len(layers)
                or data["routing"] not in ("direct", "shared") or data["rows"] < 1
                or ("baseline_routing" in data) != data["kernel"].endswith("_vs_direct")
                or ("baseline_routing" in data and
                    (data["baseline_routing"] != "direct" or data["routing"] != "shared"))
                or not 1 <= data["top_k"] <= data["experts"]
                or (data.get("schema") == "metalinfer-minicpm5-moe.v1"
                    and not 0 < data.get("routed_scaling_factor", 0) < float("inf"))):
            raise ValueError("invalid routed expert dimensions or weight digest")
    if data.get("case") == "mps_projection":
        count = data.get("projections", 1)
        expected = {"linear": 1, "swiglu": 2 * count}.get(data["mode"])
        if (data.get("backend") != "torch_mps" or type(count) is not int or count not in (1, 8)
                or (count == 8 and data["mode"] != "swiglu") or len(data["weights"]) != expected
                or len(set(data["weights"])) != expected
                or any(w not in data["checkpoint_sha256"] for w in data["weights"])
                or any(type(data[k]) is not int or data[k] <= 0
                       for k in ("packed_nbytes", "hidden_size", "outputs"))
                or data["hidden_size"] % 128):
            raise ValueError("invalid MPS projection weights, dimensions or backend")
    if data.get("schema") == "metalinfer-mflux.v1":
        mode = data.get("case")
        if (type(data["layer"]) is not int or data["layer"] < 0 or type(data["rows"]) is not int
                or data["rows"] < 1 or data["rms_eps"] != 1e-6):
            raise ValueError("invalid encoder probe settings")
        required = {"model.safetensors.index.json"}
        if mode in ("text_mlp", "text_mlp_tiles"):
            weights = {"mlp.gate_proj", "mlp.up_proj", "post_attention_layernorm"}
        elif mode in ("text_qk", "text_project", "text_project_steps", "text_attention", "text_qkv_attention"):
            required.add("rotary_emb.inv_freq")
            weights = {"input_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                       "self_attn.q_norm", "self_attn.k_norm"}
            if mode.endswith("attention"):
                weights.add("self_attn.v_proj")
        else:
            raise ValueError("unknown encoder probe")
        required.update(f"layers.{data['layer']}.{key}.weight" for key in weights)
        if not required.issubset(data["checkpoint_sha256"]):
            raise ValueError("missing encoder weight digest")
    if data.get("case") in ("head", "head_step", "head_sweep"):
        if any(type(data[k]) is not int or data[k] <= 0 for k in ("head_nbytes", "hidden_size", "vocab")):
            raise ValueError("invalid prepared head dimensions or storage")
        if data.get("head_bits") not in (4, 5):
            raise ValueError("invalid prepared head bit width")
        if data["case"] == "head_sweep":
            length = data["prompt_length"]
            if length < 8 or data.get("positions") != [i * (length - 1) // 7 for i in range(8)]:
                raise ValueError("invalid head sweep positions")
    expected = check_series(data, qualified=True)
    if data["paired_t"] != expected["paired_t"]:
        raise ValueError("incorrect paired t statistic")
    if path.with_suffix(".md").read_text(encoding="utf-8") != measurement.render_md(data):
        raise ValueError("checkpoint Markdown differs from the raw receipt")


def check_receipts(errors: list[str]) -> tuple[int, int, int, int, set[str]]:
    rdir = ROOT / "evidence" / "receipts"
    mlx = torch = power = paired = 0
    checkpoints = set()
    for p in sorted(rdir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            schema = data.get("schema")
            if "power" in p.name:
                if schema not in ("metalinfer-power.v1", "metalinfer-power-paired.v1") or data.get("valid") is not True:
                    raise ValueError("invalid power receipt")
                power += 1
                continue
            if p.name.endswith("_vs_mlx.json"):
                mlx += 1
                check_series(data, qualified=False)
            elif p.name.endswith("_vs_torch_mps.json"):
                torch += 1
                if data.get("backend") != "torch_mps":
                    raise ValueError("expected torch_mps backend")
                check_series(data, qualified=False)
            elif schema in ("metalinfer-tune.v1", "metalinfer-native.v1", "metalinfer-mlx-lm.v1",
                            "metalinfer-inkling.v1", "metalinfer-dense.v1", "metalinfer-h3.v1", "metalinfer-mflux.v1",
                            "metalinfer-qwen4.v1", "metalinfer-minicpm5-moe.v1", "metalinfer-mps-projection.v1"):
                check_digest(data["source_sha256"])
                if schema in ("metalinfer-tune.v1", "metalinfer-native.v1"):
                    if not data["results"] or not data["measured_utc"]:
                        raise ValueError("missing profile results or measurement time")
                    if schema == "metalinfer-tune.v1":
                        check_tuning(data)
                    else:
                        check_native(p.stem, data)
                    for result in data["results"]:
                        check_series(result, qualified=True)
                        paired += 1
                else:
                    checkpoints.add(p.name)
                    check_checkpoint(p, data)
                    paired += 1
            else:
                continue
            if not p.with_suffix(".md").is_file():
                raise ValueError("missing companion Markdown")
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError, ArithmeticError, OSError) as exc:
            errors.append(f"{p.name}: {exc}")
    return mlx, torch, power, paired, checkpoints


def check_checkpoint_tables(errors: list[str], receipts: set[str]) -> None:
    """Check published rows against their own paired samples and units."""
    doc = ROOT / "evidence" / "checkpoints.md"
    scale = None
    seen = set()
    for number, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
        if "| Baseline " in line:
            scale = 1000 if "| Baseline ms | Candidate ms |" in line else (
                1 if "| Baseline µs | Candidate µs |" in line else None)
        if not line.startswith("| ["):
            continue
        match = re.search(r"\]\(receipts/([\w-]+\.json)\)", line)
        try:
            if not match or not scale:
                raise ValueError("expected a receipt link and explicit ms or µs columns")
            if match[1] not in receipts or match[1] in seen:
                raise ValueError(f"unknown or repeated checkpoint receipt {match[1]}")
            seen.add(match[1])
            data = json.loads((doc.parent / "receipts" / match[1]).read_text(encoding="utf-8"))
            if (_uses_prefix(data)
                    and f"{data['prefix_nbytes'] / 2**20:.2f} MiB" not in line):
                raise ValueError("prefix cache size differs from the raw receipt")
            if _uses_pack(data):
                storage = f"{data['packed_nbytes']/2**20:.2f} MiB / {data['pack_peak_nbytes']/2**20:.2f} MiB"
                if storage not in line:
                    raise ValueError("packed storage or peak differs from the raw receipt")
            if (data.get("case") == "mps_projection"
                    and f"{data['packed_nbytes']/2**20:.2f} MiB" not in line):
                raise ValueError("MPS projection storage differs from the raw receipt")
            if (data.get("case") in ("head", "head_step", "head_sweep")
                    and f"{data['head_nbytes'] / 2**20:.2f} MiB" not in line):
                raise ValueError("prepared head size differs from the raw receipt")
            medians = [data[arm + "_stats"]["median_us"] / scale for arm in ("baseline", "candidate")]
            note = " †" if data["recommendation"] == "inconclusive" else ""
            expected = (f"{note} | {medians[0]:.2f} | {medians[1]:.2f} | "
                        f"{data['median_delta_pct']:+.2f}% | {data['wins']}/{data['blocks']} |")
            if line[match.end():] != expected:
                raise ValueError(f"expected {match[1]} to show {expected}")
        except (KeyError, ValueError, TypeError, OSError) as exc:
            errors.append(f"evidence/checkpoints.md line {number}: {exc}")
    for name in sorted(receipts - seen):
        errors.append(f"evidence/checkpoints.md: missing row for {name}")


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
    n_mlx, n_torch, n_pow, n_series, checkpoints = check_receipts(errors)
    check_checkpoint_tables(errors, checkpoints)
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
        f"{n_series} tuning, native and checkpoint series, {n_pow} valid power receipts, charts synced."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
