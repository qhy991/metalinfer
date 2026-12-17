"""Local checkpoint discovery. Read only configuration, indexes and tensor headers."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shlex

_INDEX = "model.safetensors.index.json"
_SHARD = re.compile(r"model(?:\.safetensors)?-(\d+)-of-(\d+)\.safetensors")
_EXPERT = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight")
_MAX_HEADER = 64 * 1024 * 1024


def text_backbone(path: Path, config: dict) -> str | None:
    """Resolve the explicit local text loader without importing checkpoint code."""
    kind = config.get("model_type")
    if (kind == "qwen3_5" and config.get("architectures") == ["Qwen3_5Model"]
            and (path / "readout.safetensors").is_file()):
        return "d3"
    return {"minicpm_ocr": "minicpm-ocr", "qwen3_asr": "qwen3-asr"}.get(kind)


def _object(path: Path, *, header=False):
    if not path.is_file():
        raise ValueError(f"missing {path.name}")
    with path.open("rb") as f:
        size = path.stat().st_size
        length = int.from_bytes(f.read(8), "little") if header else size
        if not 0 < length <= min(size - f.tell(), _MAX_HEADER):
            raise ValueError(f"invalid metadata length in {path.name}")
        data = json.loads(f.read(length))
        if not isinstance(data, dict):
            raise ValueError(f"expected a JSON object in {path.name}")
        return data, size - f.tell()


def _tensors(path: Path):
    data, nbytes = _object(path, header=True)
    data.pop("__metadata__", None)
    if not data:
        raise ValueError(f"empty tensor archive {path.name}")
    end = 0
    for item in sorted(data.values(), key=lambda v: v["data_offsets"]):
        start, stop = item["data_offsets"]
        shape, dtype = item["shape"], item["dtype"]
        if (type(start) is not int or type(stop) is not int or start != end or stop < start
                or not isinstance(shape, list) or len(shape) > 128
                or any(type(n) is not int or not 0 <= n < 2**64 for n in shape)
                or not isinstance(dtype, str) or not dtype):
            raise ValueError(f"invalid tensor layout in {path.name}")
        bits = re.match(r"^(?:BF|[FIU])(8|16|32|64)(?:_|$)", dtype)
        if bits and math.prod(shape) * (int(bits[1]) // 8) != stop - start:
            raise ValueError(f"shape and length disagree in {path.name}")
        end = stop
    if end != nbytes:
        raise ValueError(f"incomplete or oversized tensor data in {path.name}")
    return data


def _archives(path: Path):
    index = path / _INDEX
    if index.is_file():
        mapping = _object(index)[0]["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("empty or invalid weight_map")
        names = sorted(set(mapping.values()))
        if any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
            raise ValueError("expected local safetensors filenames in weight_map")
    else:
        mapping = {}
        names = sorted(f.name for f in path.glob("model*.safetensors"))
    shards = [m for name in names if (m := _SHARD.fullmatch(name))]
    totals = {int(m[2]) for m in shards}
    positions = {int(m[1]) for m in shards}
    expected = max(totals, default=max(len(names), 1))
    # Converters use both 0..N-1 and 1..N filenames.
    if shards and (len(totals) != 1 or len(positions) != len(shards)
                   or len(names) != len(shards) or max(positions) > expected
                   or (0 in positions and expected in positions)):
        raise ValueError("inconsistent shard numbering")
    loaded = {}
    for name in names:
        if (path / name).is_file():
            loaded[name] = _tensors(path / name)
    for key, name in mapping.items():
        if name in loaded and key not in loaded[name]:
            raise ValueError(f"indexed tensor missing in {name}")
    return loaded, expected


def mflux_text_layout(path: Path, files=None):
    """Recognize an indexed BF16 encoder from headers, without inventing model settings."""
    index = _object(path / _INDEX)[0]
    version = index.get("metadata", {}).get("mflux_version")
    if not isinstance(version, str) or not version:
        raise ValueError("missing config.json or MFLUX encoder metadata")
    if files is None:
        files, _ = _archives(path)
    tensors = {key: files[filename][key] for key, filename in index["weight_map"].items()}
    layers = {int(m[1]) for key in tensors if (m := re.match(r"layers\.(\d+)\.", key))}
    if not layers or max(layers) + 1 != len(layers):
        raise ValueError("expected consecutive MFLUX encoder layers")

    def require(key, shape, dtype="BF16"):
        tensor = tensors.get(key)
        if not tensor or tensor["shape"] != shape or tensor["dtype"] != dtype:
            raise ValueError(f"expected {key} with shape {shape} and type {dtype}")

    def channels(key):
        shape = tensors.get("layers.0." + key + ".weight", {}).get("shape", [])
        if len(shape) != 2 or not shape[0] or shape[0] % 128:
            raise ValueError(f"invalid MFLUX {key} dimensions")
        return shape[0]

    width = channels("self_attn.q_proj")
    kv = channels("self_attn.k_proj")
    hidden = channels("mlp.gate_proj")
    if width % kv:
        raise ValueError("incompatible MFLUX attention heads")
    require("rotary_emb.inv_freq", [64], "F32")
    require("norm.weight", [width])
    shapes = {
        "input_layernorm": [width], "post_attention_layernorm": [width],
        "self_attn.q_norm": [128], "self_attn.k_norm": [128],
        "self_attn.q_proj": [width, width], "self_attn.o_proj": [width, width],
        "self_attn.k_proj": [kv, width], "self_attn.v_proj": [kv, width],
        "mlp.gate_proj": [hidden, width], "mlp.up_proj": [hidden, width],
        "mlp.down_proj": [width, hidden],
    }
    for i in sorted(layers):
        for name, shape in shapes.items():
            require(f"layers.{i}.{name}.weight", shape)
    return dict(model_type="mflux_text", mflux_version=version, num_hidden_layers=len(layers),
                hidden_size=width, intermediate_size=hidden, num_attention_heads=width // 128,
                num_key_value_heads=kv // 128)


def _expert_layers(tensors, count):
    # A partial MiniCPM5 download is useful only when a whole expert bank
    # is available in a single shard. The probe generates routing scores.
    layers = {}
    for key, meta in tensors.items():
        m = _EXPERT.fullmatch(key)
        if m and meta["dtype"] == "BF16" and int(m[2]) < count:
            layers.setdefault(int(m[1]), set()).add((int(m[2]), m[3]))
    return sorted(i for i, bank in layers.items() if len(bank) == 3 * count)


def _probes(path, cfg, files, complete):
    kind = cfg.get("model_type", cfg.get("_class_name"))
    indexed = (path / _INDEX).is_file()
    single = files.get("model.safetensors", {})

    def has_bf16(prefix, names):
        return all(any(tensors.get(prefix + name + ".weight", {}).get("dtype") == "BF16"
                       for tensors in files.values()) for name in names)

    projections = ("gate_proj", "up_proj", "down_proj")
    if kind == "minicpm5_moe" and cfg.get("hidden_act") == "silu":
        if complete and indexed:
            first = cfg.get("first_k_dense_replace", 0)
            prefix = f"model.layers.{first}.mlp."
            shared = cfg.get("n_shared_experts") == 1 and has_bf16(prefix + "shared_experts.", projections)
            if shared:
                yield ("dense", "--component", "minicpm5-shared", "--pack")
            if (all(any(prefix + "gate." + key in tensors for tensors in files.values())
                    for key in ("weight", "e_score_correction_bias"))
                    and has_bf16(prefix + "experts.0.", projections)):
                if shared:
                    yield ("experts", "--routed", "--layer", str(first), "--rows", "1")
                yield ("experts", "--all-layers", "--rows", "8", "--routing", "shared", "--correlated")
                return
        for shard, tensors in files.items():
            layers = _expert_layers(tensors, cfg["n_routed_experts"])
            if layers:
                yield ("experts", "--shard", shard, "--layer", str(layers[0]), "--rows", "8",
                       "--routing", "shared", "--correlated")
        return
    if not complete:
        return
    if kind == "MiniMaxH3DiTModel" and indexed:
        yield ("h3", "--case", "qkv", "--rows", "1024")
    elif kind == "mflux_text" and indexed:
        yield ("text_encoder", "--case", "text_qk", "--rows", "1024")
    elif kind == "qwen3_vl" and indexed and cfg.get("text_config", {}).get("head_dim") == 128:
        yield ("h3", "--case", "text_qk", "--rows", "1024")
    elif kind == "inkling2" and indexed and cfg.get("quantization", {}).get("bits") == 4:
        yield ("inkling", "--rows", "8", "--routing", "shared", "--correlated")
    elif kind == "qwen4_moe" and indexed:
        yield ("hybrid", "--case", "sparse_step", "--rows", "16384", "--all-layers")
        shared = "model.language_model.layers.0.mlp.shared_expert."
        if has_bf16(shared, projections):
            yield ("dense", "--component", "qwen4-shared", "--pack")
        quant = cfg.get("quantization_config", {})
        if quant.get("quant_method") == "fp8" and quant.get("weight_block_size") == [128, 128]:
            yield ("experts", "--rows", "8", "--routing", "shared", "--correlated")
    elif kind == "qwen3_tts" and single:
        yield ("dense", "--component", "tts-talker")
        yield ("dense", "--component", "tts-predictor")
    elif kind == "lfm3_vl" and single:
        yield ("dense", "--component", "d1-text")
    elif kind == "lfm3" and has_bf16("model.layers.0.feed_forward.", ("w1", "w3", "w2")):
        yield ("dense", "--component", "lfm3", "--pack")
    elif kind == "qwen3" and cfg.get("architectures") == ["DFlash2DraftModel"]:
        if (isinstance(cfg.get("dflash_config"), dict) and cfg.get("hidden_act") == "silu"
                and has_bf16("layers.0.mlp.", projections)):
            yield ("dense", "--component", "dflash2")
    elif kind == "qwen3_5" and "score.weight" in single:
        yield ("dense", "--component", "ocr-jev")
    elif kind in ("qwen3", "qwen3_5", "llama", "minicpm_ocr", "qwen3_asr"):
        backbone = text_backbone(path, cfg)
        yield ("mlx_lm", "--case", "inspect", *(("--text-backbone", backbone) if backbone else ()))


def inspect_checkpoint(path: Path):
    result = dict(path=str(path), model_type=None, status="invalid", probes=[])
    try:
        files, expected = _archives(path)
        if (path / "config.json").exists():
            config = _object(path / "config.json")[0]
        else:
            config = mflux_text_layout(path, files)
        result["model_type"] = config.get("model_type", config.get("_class_name"))
        result.update(shards=len(files), expected_shards=expected)
        complete = len(files) == expected
        for tool, *args in _probes(path, config, files, complete):
            result["probes"].append([f"tools/bench_{tool}.py", "--model", str(path), *args])
        result["status"] = "complete" if complete else ("partial" if files else "missing")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        result.update(error=str(exc), probes=[])
    return result


def _directories(root: Path):
    def checkpoint(path):
        return (path / "config.json").is_file() or (path / _INDEX).is_file()

    def components(parent):
        for component in ("transformer", "text_encoder"):
            path = parent / component
            if checkpoint(path):
                yield path

    if not root.is_dir() or checkpoint(root):
        yield root
        return
    # Stop at manifests. For Hugging Face caches visit snapshots only,
    # so even large blob stores need no directory listing.
    for model in sorted(root.iterdir()):
        if model.name.startswith(".") or model.name in ("blobs", "refs") or not model.is_dir():
            continue
        if checkpoint(model):
            yield model
            continue
        snapshots = model if model.name == "snapshots" else model / "snapshots"
        if snapshots.is_dir():
            for revision in sorted(snapshots.iterdir()):
                if checkpoint(revision):
                    yield revision
                elif revision.is_dir():
                    yield from components(revision)
        else:
            yield from components(model)
            for variant in sorted(model.iterdir()):
                if not variant.name.startswith(".") and variant.is_dir():
                    yield from components(variant)


def scan(roots):
    seen = set()
    for root in roots:
        try:
            for path in _directories(Path(root).expanduser().absolute()):
                unique = path.resolve()
                if unique not in seen:
                    seen.add(unique)
                    yield inspect_checkpoint(path)
        except (OSError, RuntimeError) as exc:
            yield dict(path=str(root), model_type=None, status="invalid", probes=[], error=str(exc))


def report(roots, as_json):
    rows = list(scan(roots))
    if as_json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif not rows:
        print("No local checkpoints found.")
    else:
        for row in rows:
            shards = f" · {row['shards']}/{row['expected_shards']} shards" if "shards" in row else ""
            print(f"{row['model_type'] or 'unknown'} · {row['status']}{shards} · {row['path']}")
            if row.get("error"):
                print(f"  {row['error']}")
            elif not row["probes"]:
                print("  No matching probe for the available weights.")
            for command in row["probes"]:
                print("  uv run --locked --no-dev --extra mlx-lm --python 3.12 python " + shlex.join(command))
    return int(not any(row["probes"] for row in rows))
