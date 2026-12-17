"""Shared measurement guard for paired local-checkpoint probes."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from metalinfer import _measurement as measurement


def add_options(cli):
    cli.add_argument("--model", type=Path, required=True, help="Local checkpoint directory")
    cli.add_argument("--lock", type=Path, default=Path("/tmp/enginetailor-metal.lock"))
    cli.add_argument("--save-dir", type=Path, help="Write paired JSON and Markdown receipts")


class TensorIndex:
    """Read selected tensors from local, indexed MLX safetensors archives."""

    def __init__(self, directory: Path, *, shard: str | None = None, index_only: bool = False):
        self.directory = directory
        self.config, self.digests = {}, {}
        if index_only:
            if shard is not None:
                raise ValueError("an indexed checkpoint cannot select a single shard")
        else:
            config = (directory / "config.json").read_bytes()
            self.config = json.loads(config)
            self.digests["config.json"] = hashlib.sha256(config).hexdigest()
        if shard is None:
            index = (directory / "model.safetensors.index.json").read_bytes()
            self.files = json.loads(index)["weight_map"]
            if any(Path(name).name != name or not name.endswith(".safetensors")
                   for name in self.files.values()):
                raise ValueError("expected local safetensors filenames in weight_map")
            self.digests["model.safetensors.index.json"] = hashlib.sha256(index).hexdigest()
        else:
            from safetensors import safe_open

            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError("expected the filename of a safetensors shard in the model directory")
            with safe_open(directory / shard, framework="mlx") as archive:
                self.files = dict.fromkeys(archive.keys(), shard)
        self._archives = {}

    def __getitem__(self, key):
        import mlx.core as mx

        filename = self.files[key]
        if filename not in self._archives:
            self._archives[filename] = mx.load(str(self.directory / filename))
        tensor = self._archives[filename][key]
        mx.eval(tensor)
        self.digests[key] = hashlib.sha256(memoryview(tensor.view(mx.uint8))).hexdigest()
        return tensor

    def release_shards(self):
        """Release evaluated source weights once a sweep owns its stacked matrices."""
        self._archives.clear()

    def rows(self, key, indices):
        """Gather selected rows on disk, without materializing a full expert bank."""
        import mlx.core as mx
        from safetensors import safe_open

        path = self.directory / self.files[key]
        with safe_open(path, framework="mlx") as archive:
            tensor = archive.get_slice(key)
            shape = tensor.get_shape()
            if not indices or not shape or not all(0 <= i < shape[0] for i in indices):
                raise ValueError(f"invalid row index for {key}")
            if tensor.get_dtype() == "BF16":
                # safetensors converts MLX slices through NumPy, which lacks
                # BF16. Keep the bits intact using the validated archive layout.
                row_bytes = 2 * math.prod(shape[1:])
                with path.open("rb") as f:
                    header_len = int.from_bytes(f.read(8), "little")
                    entry = json.loads(f.read(header_len))[key]
                    start, end = entry["data_offsets"]
                    if (entry["dtype"] != "BF16" or entry["shape"] != shape
                            or end - start != row_bytes * shape[0]):
                        raise ValueError(f"inconsistent BF16 layout for {key}")
                    blocks = []
                    for i in indices:
                        f.seek(8 + header_len + start + i * row_bytes)
                        raw = f.read(row_bytes)
                        if len(raw) != row_bytes:
                            raise ValueError(f"short read for {key}")
                        blocks.append(mx.array(memoryview(raw).cast("H"), mx.uint16))
                data = mx.stack(blocks).view(mx.bfloat16).reshape(len(indices), *shape[1:])
            else:
                data = mx.concatenate([tensor[i:i+1] for i in indices])
        self.digests[key] = hashlib.sha256(memoryview(data.view(mx.uint8))).hexdigest()
        return data


def compact_routes(indices):
    """Remap a batch of original expert IDs into its selected weight bank."""
    import mlx.core as mx

    original = indices.tolist()
    experts = sorted({e for row in original for e in row})
    remap = {expert: i for i, expert in enumerate(experts)}
    compact = mx.array([[remap[e] for e in row] for row in original], mx.uint32)
    return original, experts, compact


def prepare_packed(prepare, nbytes):
    """Count retained buffers and peak extra active MLX memory during preparation."""
    import mlx.core as mx

    mx.synchronize()
    start = mx.get_active_memory()
    mx.reset_peak_memory()
    packed = prepare()
    mx.synchronize()
    peak = mx.get_peak_memory() - start
    size = nbytes(packed)
    if not 0 < size <= peak:
        raise ValueError(f"inconsistent packed storage {size} and peak {peak}")
    return packed, dict(packed_nbytes=size, pack_peak_nbytes=peak)


def _revision(script):
    return {
        "source_sha256": measurement.source_digest(),
        "harness_sha256": hashlib.sha256(Path(script).read_bytes()).hexdigest(),
        "guard_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def run(args, script, prepare):
    revision = _revision(script)
    with measurement.metal_locks(args.lock) as locks:
        measurement.wait_for_idle()
        measure = prepare(args)
        measurement.gpu_utilization()
        time.sleep(1)
        measurement.wait_for_idle()
        result = measurement.checked_run(measure, revision["source_sha256"])
        if revision != _revision(script):
            raise RuntimeError("source changed during timing")

    result.update(**revision, locks=locks, failures=0)
    a, b = result["candidate_stats"], result["baseline_stats"]
    print(f"{result['kernel']}  baseline {b['median_us']} us  candidate {a['median_us']} us  "
          f"{result['wins']}/{result['blocks']} wins  {result['recommendation']}")
    if args.save_dir:
        measurement.write_receipt(args.save_dir, result)
