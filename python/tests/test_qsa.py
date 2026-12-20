"""Independent MLX checks for partial rotation and compressed decode scores."""
import math
import unittest
from unittest.mock import patch

import mlx.core as mx
import metalinfer as mi


def _bf(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def _rotated(x, scale, positions, freq, eps):
    x = mx.fast.rms_norm(x.astype(mx.float32), scale, eps).astype(mx.bfloat16)
    angle = positions[:, None, None].astype(mx.float32) * freq
    c, s = mx.cos(angle), mx.sin(angle)
    left = x[..., :32].astype(mx.float32)
    right = x[..., 32:64].astype(mx.float32)
    return mx.concatenate([left * c - right * s, left * s + right * c, x[..., 64:]], axis=-1).astype(x.dtype)


class TestPreparation(unittest.TestCase):
    def setUp(self):
        mx.random.seed(277)
        self.freq = 1e7 ** (-mx.arange(32, dtype=mx.float32) / 32)

    def test_interleaved_projection(self):
        for rows, hq, hk, eps in [(1, 1, 1, 1e-5), (7, 4, 2, 1e-6), (257, 16, 2, 1e-6)]:
            q, k = _bf(rows, hq, 512), _bf(rows, hk, 256)
            sq, sk = mx.random.normal((256,)), mx.random.normal((256,))
            pos = mx.arange(rows, dtype=mx.uint32) * 127
            outputs = mi.qsa_prep_qk(q, k, sq, sk, pos, self.freq, eps=eps)
            for x, w, y in [(q[..., :256], sq, outputs[0]), (k, sk, outputs[1])]:
                ref = _rotated(x, w, pos, self.freq, eps).swapaxes(0, 1)[None]
                self.assertEqual(y.shape, ref.shape)
                self.assertEqual(y.dtype, mx.bfloat16)
                self.assertTrue(mx.array_equal(y[..., 64:], ref[..., 64:]).item())
                self.assertTrue(mx.array_equal(y, ref).item(), (rows, mx.sum(y != ref).item()))

    def test_decode_scores(self):
        for n in (1, 3, 4, 257, 2049):
            q, k = _bf(4, 128), _bf(n, 128)
            w = mx.random.normal((128,))
            pos = mx.array([n * 4 + 1], mx.uint32)
            y = mi.qsa_decode_scores(q, k, w, pos, self.freq)
            rotated = _rotated(q[None], w, pos, self.freq, 1e-6)[0]
            dots = rotated.astype(mx.float32) @ k.astype(mx.float32).T
            ref = mx.sum(mx.maximum(dots, 0), axis=0, keepdims=True) / math.sqrt(128)
            self.assertEqual(y.shape, (1, n))
            self.assertTrue(mx.allclose(y, ref, atol=2e-5, rtol=1e-5).item())
            count = min(8, n)
            self.assertTrue(mx.array_equal(mi.qsa_block_mask(y, count), mi.qsa_block_mask(ref, count)).item())

    @patch("metalinfer.device.architecture", return_value="other")
    def test_portable_rotation(self, _architecture):
        pos = mx.array([0, 127, 32768], mx.uint32)
        q, k, w = _bf(3, 4, 512), _bf(3, 2, 256), mx.random.normal((256,))
        out_q, out_k = mi.qsa_prep_qk(q, k, w, w, pos, self.freq)
        for x, y in [(q[..., :256], out_q), (k, out_k)]:
            ref = _rotated(x, w, pos, self.freq, 1e-6).swapaxes(0, 1)[None]
            self.assertTrue(mx.array_equal(y, ref).item())
        raw, keys = q[-1, :, :128], _bf(33, 128)
        scores = mi.qsa_decode_scores(raw, keys, w[:128], pos[-1:], self.freq)
        rotated = _rotated(raw[None], w[:128], pos[-1:], self.freq, 1e-6)[0]
        dots = rotated.astype(mx.float32) @ keys.astype(mx.float32).T
        ref = mx.sum(mx.maximum(dots, 0), axis=0, keepdims=True) / math.sqrt(128)
        self.assertTrue(mx.array_equal(scores, ref).item())

    def test_invalid_metadata(self):
        pos = mx.array([2026], mx.uint32)
        q, k = _bf(1, 4, 512), _bf(1, 2, 256)
        w = mx.ones((256,))
        for args in [(q, k, w, w, pos, self.freq[:16]), (q, k, w, w, pos.astype(mx.int32), self.freq),
                     (q, k, w, w[:128], pos, self.freq), (q, k, w.astype(mx.bfloat16), w, pos, self.freq),
                     (q[:, :3], k, w, w, pos, self.freq), (q[..., :256], k, w, w, pos, self.freq)]:
            with self.assertRaises(ValueError):
                mi.qsa_prep_qk(*args)
        for raw, keys, scale in [(_bf(4, 128), _bf(2, 128), w), (_bf(3, 128), _bf(2, 128), w[:128]),
                                 (_bf(4, 128), _bf(2, 64), w[:128])]:
            with self.assertRaises(ValueError):
                mi.qsa_decode_scores(raw, keys, scale, pos, self.freq)
        with self.assertRaises(ValueError):
            mi.qsa_prep_qk(q, k, w, w, pos, self.freq, eps=float("nan"))


class TestGatedAttention(unittest.TestCase):
    def setUp(self):
        mx.random.seed(283)

    def test_decode_schedule(self):
        from metalinfer.device import qsa_splits

        for n in (1023, 1024, 8193, 16383, 16384, 65535, 65536):
            with self.subTest(length=n):
                q, p = _bf(1, 16, 1, 256), _bf(1, 16, 512)
                k = _bf(1, 2, n, 256)
                v = _bf(1, 2, n, 256)
                mask = (mx.arange(n) % 13 < 3).reshape(1, 1, 1, n)
                for visible in (None, mask):
                    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=visible)
                    ref = (y.reshape(1, 16, 256) * mx.sigmoid(p[..., 256:])).reshape(1, 1, -1)
                    actual = mi.qsa_gated_attention(q, k, v, p, visible)
                    self.assertEqual(actual.shape, ref.shape)
                    self.assertTrue(mx.array_equal(actual, ref).item(), (n, mx.sum(actual != ref).item()))
                    if n >= 1024:
                        direct = mi.qsa_gated_attention(q, k, v, p, visible, splits=qsa_splits(n))
                        self.assertTrue(mx.allclose(direct, ref, atol=0.003, rtol=0.02).item())

    def test_strides_and_empty_splits(self):
        n = 257
        q = _bf(1, 4, 2, 512)[:, :, -1:, ::2]
        k = _bf(1, n + 9, 2, 256)[:, :n].swapaxes(1, 2)
        v = _bf(1, 2, n, 512)[..., 1::2]
        p = _bf(1, 4, 512)
        mask = mx.arange(n * 2)[::2] % 5 == 2
        for keep in (mask, mx.ones((1, n), mx.bool_), mx.zeros((n,), mx.bool_)):
            y = mi.qsa_gated_attention(q, k, v, p, keep, splits=96, scale=0.04)
            weights = (q.astype(mx.float32) @ mx.repeat(k.astype(mx.float32), 2, axis=1).swapaxes(2, 3)) * 0.04
            weights = mx.where(keep, mx.softmax(mx.where(keep, weights, -1e30), axis=-1), 0)
            out = weights @ mx.repeat(v.astype(mx.float32), 2, axis=1)
            ref = out.reshape(1, 4, 256).astype(q.dtype) * mx.sigmoid(p[..., 256:])
            self.assertTrue(mx.allclose(y, ref.reshape(y.shape), atol=0.003, rtol=0.02).item())
        self.assertEqual(mx.max(mx.abs(y)).item(), 0)

    def test_invalid_attention(self):
        q, p, k = _bf(1, 4, 1, 256), _bf(1, 4, 512), _bf(1, 2, 256, 256)
        for args in [(q, k, k, p[..., :256]), (q, k, k[..., :255], p),
                     (q, k, k, p, mx.zeros((256,))), (q, k, k, p, mx.ones((2, 128), mx.bool_))]:
            with self.assertRaises(ValueError):
                mi.qsa_gated_attention(*args)
        for options in ({"scale": 0}, {"splits": 31}, {"splits": True}, {"splits": 1056}):
            with self.assertRaises(ValueError):
                mi.qsa_gated_attention(q, k, k, p, **options)
