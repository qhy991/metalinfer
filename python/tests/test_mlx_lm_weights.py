"""Hermetic weight loading and route compaction tests for local probes."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx


@unittest.skipUnless(find_spec("safetensors"), "requires the optional checkpoint dependencies")
class TestTensorIndex(unittest.TestCase):
    def setUp(self):
        from tools.checkpoint_bench import TensorIndex

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.index = TensorIndex
        self.name = "local.safetensors"
        self.tensors = {
            "bf": (mx.arange(7 * 13 * 5) - 256).reshape(7, 13, 5).astype(mx.bfloat16),
            "packed": mx.arange(7 * 2, dtype=mx.uint32).reshape(7, 2),
            "scale": mx.linspace(0, 1, 7),
        }
        mx.save_safetensors(str(self.root / self.name), self.tensors)
        (self.root / "config.json").write_text("{}")

    def test_shard_without_index(self):
        index = self.index(self.root, shard=self.name)
        for key, x in self.tensors.items():
            self.assertTrue(mx.array_equal(index[key], x).item())
        for name in ("../local.safetensors", "weights.bin", str(self.root / self.name)):
            with self.assertRaises(ValueError):
                self.index(self.root, shard=name)

    def test_select_rows_and_hash(self):
        mapping = {"weight_map": dict.fromkeys(self.tensors, self.name)}
        (self.root / "model.safetensors.index.json").write_text(json.dumps(mapping))
        index = self.index(self.root)
        rows = [6, 0, 2, 2]
        for key, original in self.tensors.items():
            sliced = index.rows(key, rows)
            expected = original[mx.array(rows)]
            self.assertEqual(sliced.dtype, original.dtype)
            self.assertTrue(mx.array_equal(sliced, expected).item())
            digest = hashlib.sha256(memoryview(expected.view(mx.uint8))).hexdigest()
            self.assertEqual(index.digests[key], digest)
        for invalid in ([], [-1], [7]):
            with self.assertRaises(ValueError):
                index.rows("bf", invalid)

    def test_compact_routes_keep_order_and_duplicates(self):
        from tools.checkpoint_bench import compact_routes

        ids = mx.array([[21, 5, 21], [0, 7, 21]], mx.uint32)
        original, active, mapped = compact_routes(ids)
        self.assertEqual(original, ids.tolist())
        self.assertEqual(active, [0, 5, 7, 21])
        self.assertTrue(mx.array_equal(mx.array(active)[mapped], ids).item())


class TestExpertReference(unittest.TestCase):
    def test_expanding_selected_pairs_matches_the_full_bank(self):
        import sys
        from unittest.mock import patch
        tools = str(Path(__file__).resolve().parents[2] / "tools")
        with patch.object(sys, "path", [tools, *sys.path]):
            import bench_experts as experts

        mx.random.seed(305)
        weights = mx.to_fp8(mx.random.normal((5, 128, 256)))
        scales = mx.random.uniform(0.02, 1.3, (5, 1, 2))
        x = mx.random.normal((3, 1, 1, 256)).astype(mx.bfloat16)
        ids = mx.array([[4, 2], [2, 0], [4, 0]], mx.uint32)
        full = experts._expand(weights, scales).swapaxes(1, 2)
        partial = experts._selected_fp8(weights, scales, ids)
        self.assertTrue(mx.array_equal(partial, full[ids.reshape(-1)]).item())
        slots = mx.arange(ids.size, dtype=mx.uint32).reshape(ids.shape)
        self.assertTrue(mx.array_equal(
            mx.gather_mm(x, partial, rhs_indices=slots), mx.gather_mm(x, full, rhs_indices=ids),
        ).item())
