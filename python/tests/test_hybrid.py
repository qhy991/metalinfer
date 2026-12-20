"""Four-stream read, expert softmax and compressed-key scoring against stock MLX."""
import math
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

import metalinfer as mi


def bf(*shape):
    return (mx.random.normal(shape) * 0.03).astype(mx.bfloat16)


class TestHybrid(unittest.TestCase):
    def setUp(self):
        mx.random.seed(734)

    def test_read(self):
        down, inject, up = bf(256, 8192), bf(4, 8192), bf(8192, 256)
        scale = 1 + bf(8192).astype(mx.float32)
        for shape, eps in [((8192,), 1e-6), ((1, 8192), 1e-5), ((1, 1, 8192), 1e-6),
                           ((2, 8192), 1e-5), ((2, 7, 8192), 1e-6), ((64, 8192), 1e-6),
                           ((2, 64, 8192), 1e-6), ((129, 8192), 1e-6), ((256, 8192), 1e-5)]:
            x = bf(*shape)
            mixed, gate = mi.hyper_read(x, scale, down, inject, up, eps=eps)
            norm = mx.fast.rms_norm(x.astype(mx.float32).reshape(-1, 2048), None, eps)
            norm = (norm.reshape(shape) * scale).astype(x.dtype)
            ref_gate = 2 * mx.sigmoid((norm @ inject.T) / 4)
            act = nn.silu((norm @ down.T) / 4)
            streams = mx.split(mx.sigmoid(act @ up.T) * norm, 4, axis=-1)
            ref = (streams[0] + streams[1] + streams[2] + streams[3]) * 0.25
            self.assertTrue(mx.array_equal(mixed, ref).item())
            self.assertTrue(mx.array_equal(gate, ref_gate).item())
            if x.size == 128 * 8192 and mi.architecture() == "applegpu_g17d" and mx.__version__ == "0.32.5":
                for mode in ("mpp", "matmul"):
                    m, g = mi.hyper_read(x, scale, down, inject, up, eps=eps, implementation=mode)
                    self.assertTrue(mx.array_equal(m, ref).item())
                    self.assertTrue(mx.array_equal(g, ref_gate).item())

    def test_injection_and_next_read(self):
        matrices = (1 + bf(8192).astype(mx.float32), bf(256, 8192), bf(4, 8192), bf(8192, 256))
        for batch in [(), (1, 1), (2, 3), (1, 128)]:
            x = bf(*batch, 8192)
            branch = bf(*batch, 2048)
            gates = 2 * mx.sigmoid(bf(*batch, 4))
            updated = x + (branch[..., None, :] * gates[..., None]).reshape(x.shape)
            expected = updated, *mi.hyper_read(updated, *matrices)
            actual = mi.hyper_add_read(x, branch, gates, *matrices)
            for a, b in zip(actual, expected, strict=True):
                self.assertTrue(mx.array_equal(a, b).item())
        for value, gate in [(branch[0], gates), (branch, gates.astype(mx.float32)), (branch, gates[..., :3])]:
            with self.assertRaises(ValueError):
                mi.hyper_add_read(x, value, gate, *matrices)

    def test_read_contracts(self):
        x = bf(8192)
        scale = x.astype(mx.float32)
        down, inject, up = bf(256, 8192), bf(4, 8192), bf(8192, 256)
        for args in [(x, x, down, inject, up), (x[:2048], scale, down, inject, up),
                     (x, scale, down.T, inject, up), (x, scale, down, inject, up.astype(mx.float32))]:
            with self.assertRaises(ValueError):
                mi.hyper_read(*args)
        with self.assertRaises(ValueError):
            mi.hyper_read(x, scale, down, inject, up, eps=math.nan)
        with self.assertRaises(ValueError):
            mi.hyper_read(x, scale, down, inject, up, implementation="unknown")
        for rows in (1, 32, 64, 129):
            with self.assertRaises(ValueError):
                mi.hyper_read(bf(rows, 8192), scale, down, inject, up, implementation="mpp")

    def test_topk_router(self):
        for experts, k in [(1, 1), (17, 7), (33, 3), (160, 16), (256, 8), (1024, 32)]:
            for dtype in [mx.float32, mx.float16, mx.bfloat16]:
                x = (mx.random.normal((31, experts)) * 6).astype(dtype)
                x = mx.concatenate([x, mx.full((1, experts), -1000, dtype)])
                ids, weights = mi.moe_router_softmax_topk(x, k)
                order = mx.argsort(-x, axis=-1)[:, :k]
                selected = mx.take_along_axis(x.astype(mx.float32), order, axis=-1)
                expected = mx.softmax(selected, axis=-1, precise=True).astype(mx.bfloat16)
                self.assertEqual(ids.dtype, mx.uint32)
                self.assertTrue(mx.array_equal(ids, order).item())
                self.assertTrue(mx.array_equal(weights, expected).item())

    def test_corrected_sigmoid_router(self):
        mx.random.seed(304)
        for n, k in ((1, 1), (5, 3), (33, 7), (160, 16), (256, 8), (1024, 32)):
            correction = mx.random.normal((n,)) * 0.03
            for dtype in (mx.float32, mx.bfloat16, mx.float16):
                x = (mx.random.normal((17, n)) * 7).astype(dtype)
                x = mx.concatenate([x, mx.full((1, n), -1000, dtype)])
                ids, scores = mi.moe_router_sigmoid_topk(x, correction, k, scale=3.66)
                prob = mx.sigmoid(x.astype(mx.float32))
                order = mx.argsort(-(prob + correction), axis=-1)[:, :k]
                raw = mx.take_along_axis(prob, order, axis=-1)
                expected = raw / (mx.sum(raw, axis=-1, keepdims=True) + 1e-20) * 3.66
                self.assertTrue(mx.array_equal(ids, order).item())
                self.assertEqual(scores.dtype, mx.float32)
                self.assertTrue(mx.array_equal(scores, expected).item(), (n, k, mx.max(abs(scores-expected)).item()))
        x = mx.zeros((3, 160))
        ids, scores = mi.moe_router_sigmoid_topk(x, mx.zeros(160), 16)
        self.assertTrue(mx.all(ids == mx.arange(16)).item())
        self.assertTrue(mx.all(scores == 1/16).item())
        for bias, k, scale in [(mx.ones(159), 8, 1.), (mx.ones(160, mx.bfloat16), 8, 1.),
                               (mx.ones(160), 33, 1.), (mx.ones(160), 16, float("nan"))]:
            with self.assertRaises(ValueError):
                mi.moe_router_sigmoid_topk(x, bias, k, scale=scale)

    def test_shared_expert(self):
        mx.random.seed(228)
        for k in (8, 16):
            values = bf(32, k, 1, 2048)
            shared = bf(32, 2048)
            for dtype in (mx.float32, mx.bfloat16):
                scores = mx.random.uniform(shape=(32, k)).astype(dtype)
                weighted = values[:, :, 0].astype(mx.float32) * scores[..., None].astype(mx.float32)
                combined = mx.sum(weighted, axis=1).astype(mx.bfloat16)
                for logits in (None, bf(32, 1) * 100):
                    actual = mi.moe_combine_shared(values, scores, shared, logits)
                    expected = combined + (shared if logits is None else mx.sigmoid(logits) * shared)
                    self.assertTrue(mx.array_equal(actual, expected).item())
                raw = mi.moe_combine_shared(values[:, :, 0], scores, mx.zeros_like(shared))
                self.assertTrue(mx.array_equal(raw, combined).item())
        for inputs in ((values, scores[:, :7], shared), (values, scores, shared[:, :1024]),
                       (values, scores, shared, scores), (values, scores.astype(mx.float16), shared),
                       (values.astype(mx.float32), scores, shared)):
            with self.assertRaises(ValueError):
                mi.moe_combine_shared(*inputs)

    def test_indexer(self):
        for rows, keys, stride, start in [(1, 3, 4, 0), (5, 9, 3, 8), (33, 19, 4, 18),
                                           (129, 70, 4, 221), (128, 128, 1, 0), (256, 64, 4, 21)]:
            q = bf(rows, 4, 128).transpose(1, 0, 2) * 16
            k = bf(keys, 128) * 16
            scores = mi.qsa_indexer_scores(q, k, compression=stride, first_query=start)
            dots = q.astype(mx.float32) @ k.astype(mx.float32).T
            ref = mx.sum(mx.maximum(dots, 0), axis=0) / math.sqrt(128)
            valid = (mx.arange(rows) + start + 1) // stride
            mask = mx.arange(keys) < valid[:, None]
            ref = mx.where(mask, ref, mx.finfo(mx.float32).min)
            self.assertTrue(mx.allclose(scores, ref, atol=2e-6, rtol=1e-5).item())
            simd = mi.qsa_indexer_scores(q, k, compression=stride, first_query=start, implementation="simd")
            self.assertTrue(mx.allclose(simd, scores, atol=2e-6, rtol=1e-5).item())
            self.assertTrue(mx.array_equal(scores == mx.finfo(mx.float32).min, ~mask).item())
            self.assertTrue(mx.array_equal(mx.argsort(-scores)[:, :4], mx.argsort(-ref)[:, :4]).item())

    def test_block_mask(self):
        lowest = mx.finfo(mx.float32).min
        for n, k, tail in [(1, 1, 3), (255, 17, 0), (256, 32, 1), (257, 257, 0),
                           (1023, 10, 1), (1024, 512, 0), (1025, 512, 3), (4096, 23, 2),
                           (8193, 256, 0), (32768, 2048, 3)]:
            with self.subTest(n=n, k=k):
                rows = mx.floor(mx.random.normal((9, n)) * 4)
                scores = mx.where(mx.arange(n) < mx.arange(9)[:, None] * n // 7, rows, lowest)
                result = mi.qsa_block_mask(scores, k, tail=tail)
                order = mx.argsort(-scores, axis=-1)[:, :k]
                keep = mx.put_along_axis(mx.zeros_like(scores, dtype=mx.bool_), order, mx.array(True), axis=-1)
                ref = mx.repeat(keep & (scores != lowest), 4, axis=-1)
                self.assertEqual(result.shape, (9, n * 4 + tail))
                self.assertEqual(result.dtype, mx.bool_)
                self.assertTrue(mx.array_equal(result[:, :4 * n], ref).item())
                if tail:
                    self.assertTrue(mx.all(result[:, -tail:]).item())

    @patch("metalinfer.device.architecture", return_value="other")
    def test_portable_long_mask(self, _architecture):
        for n in (8192, 8193, 32768):
            with self.subTest(n=n):
                low = mx.finfo(mx.float32).min
                prefix = mx.array([float("nan"), float("inf"), low, -0., 0.])
                ties = mx.concatenate([prefix, mx.zeros((n - 6,)), mx.array([1.])])
                sparse = mx.where(mx.arange(n) == n - 1, -2., low)
                result = mi.qsa_block_mask(mx.stack([ties, sparse]), 512, tail=3)
                index = mx.arange(n)
                expected = mx.stack([((index >= 3) & (index < 514)) | (index == n - 1), index == n - 1])
                self.assertTrue(mx.array_equal(result[:, :-3], mx.repeat(expected, 4, axis=1)).item())
                self.assertTrue(mx.all(result[:, -3:]).item())

    def test_mask_exclusions(self):
        scores = mx.array([[float("nan"), float("inf"), -float("inf"), -0., 0., -2., 1.]])
        self.assertEqual(mi.qsa_block_mask(scores, 2)[0, ::4].tolist(),
                         [False, False, False, True, False, False, True])
        self.assertEqual(mi.qsa_block_mask(scores, 7)[0, ::4].tolist(),
                         [False, False, False, True, True, True, True])
        q, k = bf(4, 8, 128), bf(2, 128)
        scores = mi.qsa_indexer_scores(q, k)
        visible = mi.qsa_block_mask(scores, 1).sum(axis=1)
        self.assertEqual(visible.tolist(), [0, 0, 0, 4, 4, 4, 4, 4])

    def test_mask_bounds(self):
        x = mx.ones((3, 2))
        for scores, k, tail in [(x[0], 1, 0), (x[:, :0], 1, 0), (bf(3, 2), 1, 0),
                                (mx.ones((1, 32769)), 1, 0), (x, 0, 1), (x, 3, 1),
                                (x, True, 2), (x, 1, -1), (x, 2, 4), (x, 1, 0.5)]:
            with self.assertRaises(ValueError):
                mi.qsa_block_mask(scores, k, tail=tail)

    def test_shape_and_bounds(self):
        for x, k in [(bf(8), 1), (bf(1, 3), 4), (bf(1, 64), 33), (bf(1, 1025), 1),
                     (mx.ones((1, 8), mx.uint32), 2), (bf(2, 4), 0)]:
            with self.assertRaises(ValueError):
                mi.moe_router_softmax_topk(x, k)
        q, k = bf(4, 3, 128), bf(3, 128)
        for implementation in ("mpp", "invalid"):
            with self.assertRaises(ValueError):
                mi.qsa_indexer_scores(q, k, implementation=implementation)
        for args in [(q[:2], k, 4, 0), (q, k.T, 4, 0), (q, k, 0, 1),
                     (q, k, 4, -1), (q, k, 4, 2**32 - 3)]:
            with self.assertRaises(ValueError):
                mi.qsa_indexer_scores(*args[:2], compression=args[2], first_query=args[3])
