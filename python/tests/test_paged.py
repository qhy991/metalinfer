"""Paged GQA against dense FP32 attention over the logical token order."""
import unittest
from unittest.mock import patch

import mlx.core as mx

from metalinfer import paged_attention_decode


class TestPagedAttention(unittest.TestCase):
    def test_partial_pages_and_empty_stripes(self):
        mx.random.seed(153)
        for dtype, d, hq, hkv, bs, count, splits, tol in (
            (mx.float32, 32, 3, 1, 7, 11, 13, 2e-6),
            (mx.float16, 96, 6, 3, 8, 4, 2, 1e-3),
            (mx.bfloat16, 128, 16, 8, 16, 256, 32, 3e-3),
            (mx.bfloat16, 256, 8, 2, 16, 128, 64, 3e-3),
            (mx.float32, 512, 2, 2, 16, 3, 256, 2e-6),
        ):
            with self.subTest(dtype=dtype, d=d, splits=splits):
                lens = [count * bs - 1, bs + 1, 1, 0]
                q = mx.random.normal((len(lens), hq, d)).astype(dtype)
                k, v = [mx.random.normal((count, bs, hkv, d)).astype(dtype) for _ in range(2)]
                table = mx.array([[(i * 5 + b) % count if i * bs < n else -1
                                   for i in range(count)] for b, n in enumerate(lens)])
                refs = []
                scale = 0.83 / d ** 0.5
                for b, n in enumerate(lens):
                    if n == 0:
                        refs.append(mx.zeros((hq, d), mx.float32))
                        continue
                    def dense(cache):
                        pages = cache[table[b, :(n + bs - 1) // bs]]
                        kv = pages.reshape(-1, hkv, d)[:n].astype(mx.float32)
                        return mx.repeat(kv, hq // hkv, axis=1).transpose(1, 0, 2)
                    dots = mx.sum(q[b, :, None, :].astype(mx.float32) * dense(k), axis=-1)
                    weights = mx.softmax(dots * scale, axis=-1, precise=True)
                    refs.append(mx.sum(weights[:, :, None] * dense(v), axis=1))
                ref = mx.stack(refs).astype(dtype)
                for parts in (1, splits):
                    out = paged_attention_decode(q, k, v, table, mx.array(lens), scale=scale, splits=parts)
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, q.shape)
                    self.assertTrue(mx.all(out[-1] == 0).item())
                    self.assertLessEqual(mx.max(mx.abs(out.astype(mx.float32) - ref)).item(), tol)

    def test_extreme_softmax_and_missing_pages(self):
        q = mx.full((2, 2, 32), 100.0)
        k = mx.full((3, 8, 1, 32), -100.0)
        k[2, 1] = 100.0
        v = mx.arange(k.size, dtype=mx.float32).reshape(k.shape)
        table = mx.array([[-1, 0, 2, 3], [-1, 999, -1, -1]])
        for parts in (1, 2, 11, 64):
            y = paged_attention_decode(q, k, v, table, mx.array([34, 32]), splits=parts)
            self.assertTrue(mx.all(y[0] == v[2, 1]).item())
            self.assertTrue(mx.all(y[1] == 0).item())

    def test_live_pages_lengths_and_scalar_options(self):
        q = mx.ones((1, 1, 32))
        kv = mx.broadcast_to(mx.arange(4, dtype=mx.float32)[:, None, None, None], (4, 8, 1, 32))
        for op in (paged_attention_decode, mx.compile(paged_attention_decode)):
            for parts in (8, 1, 8):
                def run(order, n, scale):
                    return op(q, kv, kv, mx.array([order]), mx.array([n]), scale=scale, splits=parts)
                a = run([1, 3], 8, 0.0)
                b = run([3, 2], 8, 0.0)
                c = run([3, 2], 16, 0.0)
                d = run([3, 2], 16, 1.0)
                for out, expected in zip((a, b, c, d), (1.0, 3.0, 2.5, 3.0)):
                    self.assertTrue(mx.all(out == expected).item())

    def test_invalid_metadata(self):
        q = mx.ones((1, 2, 32))
        kv = mx.ones((1, 16, 1, 32))
        for options in (dict(splits=0), dict(splits=257), dict(splits=1.5), dict(splits=True),
                        dict(scale=float("inf"))):
            with self.assertRaises(ValueError):
                paged_attention_decode(q, kv, kv, mx.array([[0]]), mx.array([1]), **options)

    def test_auto_only_for_measured_tables(self):
        from metalinfer import ops

        q = mx.ones((1, 8, 256), dtype=mx.bfloat16)
        kv = mx.ones((16, 16, 2, 256), dtype=mx.bfloat16)
        lengths = mx.array([5])
        with patch.object(mx, "__version__", "0.32.5"), \
             patch("metalinfer.device.architecture", return_value="applegpu_g17d") as arch, \
             patch.object(ops, "_paged_decode", wraps=ops._paged_decode) as launch:
            for blocks, splits in ((8, 1), (128, 16), (512, 32), (513, 1)):
                table = mx.zeros((1, blocks), mx.int32)
                y = paged_attention_decode(q, kv, kv, table, lengths, splits="auto")
                self.assertEqual(launch.call_args.args[-1], splits)
                self.assertTrue(mx.all(y == 1).item())
            table = mx.zeros((1, 128), mx.int32)
            paged_attention_decode(q, kv, kv, table, lengths, splits=7)
            self.assertEqual(launch.call_args.args[-1], 7)
            half = kv.astype(mx.float16)
            paged_attention_decode(q.astype(mx.float16), half, half, table, lengths, splits="auto")
            self.assertEqual(launch.call_args.args[-1], 1)
            arch.return_value = "unknown"
            paged_attention_decode(q, kv, kv, table, lengths, splits="auto")
            self.assertEqual(launch.call_args.args[-1], 1)

    def test_m4_auto_preserves_live_lengths_and_explicit_splits(self):
        from metalinfer import device, ops

        q = mx.ones((1, 8, 256), mx.bfloat16)
        cache = mx.broadcast_to(mx.arange(16, dtype=mx.bfloat16)[None, :, None, None], (1, 16, 2, 256))
        table = mx.zeros((1, 512), mx.int32)
        with patch.object(device, "architecture", return_value=device.G16G), \
                patch.object(device, "device_name", return_value="Apple M4"), \
                patch.object(mx, "__version__", device.MLX_VERSION), \
                patch.object(ops, "_paged_decode", wraps=ops._paged_decode) as launch:
            for parts, n, expected, chosen in (("auto", 0, 0., 4), ("auto", 7, 3., 4), (1, 16, 7.5, 1), (3, 3, 1., 3)):
                y = paged_attention_decode(q, cache, cache, table, mx.array([n]), scale=0.0, splits=parts)
                self.assertEqual(launch.call_args.args[-1], chosen)
                self.assertTrue(mx.all(y == expected).item())
            half = cache.astype(mx.float16)
            paged_attention_decode(q.astype(mx.float16), half, half, table, mx.array([3]), splits="auto")
            self.assertEqual(launch.call_args.args[-1], 1)
