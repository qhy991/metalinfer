import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

from metalinfer import LosslessBF16
from metalinfer._lossless import storage_bounds
from metalinfer._validation import lossless_geometry


class TestPackedProjection(unittest.TestCase):
    @patch("metalinfer.device.architecture", return_value="applegpu_g17d")
    def test_shared_expert_geometry(self, arch):
        w = mx.ones((512, 2048), mx.bfloat16)
        self.assertEqual(lossless_geometry(w, w, w.dtype), (512, 2048, 1, True))
        self.assertEqual(lossless_geometry(w, None, w.dtype), (512, 2048, 1, False))
        arch.return_value = ""
        self.assertEqual(lossless_geometry(w, w, w.dtype), (512, 2048, 2, False))

    def test_all_exponent_offsets_and_overflow(self):
        # Every basis vector extracts one stored column. The first group
        # contains all 16 exponent offsets. The second spans a wider range.
        i = mx.arange(128, dtype=mx.uint16)
        bits = (i & 127) | (((i % 16) + 112) << 7) | ((i % 2) << 15)
        first = bits.astype(mx.uint16).view(mx.bfloat16)
        w = mx.stack([first, -first, first, mx.zeros_like(first)])
        w[1, 9] = 2.0**-100
        p = LosslessBF16(w)
        self.assertTrue(mx.array_equal(p(mx.eye(128, dtype=w.dtype)), w.T).item())

    def test_invalid_inputs(self):
        w = mx.ones((128, 128), mx.bfloat16)
        for bad in (w[:0], w.T[0], w[:, :-1], w.astype(mx.float32)):
            with self.assertRaises(ValueError):
                LosslessBF16(bad)
            with self.assertRaises(ValueError):
                LosslessBF16(w, bad)
        p = LosslessBF16(w)
        for bad in (w[:0], w[:, :-1], w.astype(mx.float32)):
            with self.assertRaises(ValueError):
                p(bad)

    def test_vocab_tail_and_strided_inputs(self):
        mx.random.seed(73)
        weight = mx.random.normal((128, 65539)).astype(mx.bfloat16).T
        x = mx.random.normal((256,)).astype(mx.bfloat16)[::2]
        p = LosslessBF16(weight)
        self.assertLess(p.nbytes, weight.nbytes)
        self.assertTrue(mx.array_equal(p(x), x @ mx.contiguous(weight).T).item())
        # All groups overflow. This path trades space for exact values.
        mixed = mx.ones((33, 128), mx.bfloat16)
        mixed[:, 0] = 2.0**-90
        fallback = LosslessBF16(mixed)
        self.assertGreater(fallback.nbytes, mixed.nbytes)
        self.assertTrue(mx.array_equal(fallback(x), x @ mixed.T).item())

    def test_exact_storage_bounds(self):
        equal = mx.ones((7, 256), mx.bfloat16)
        wide = equal.at[:, ::128].multiply(2.0**-90)
        for pair in (False, True):
            low, high = storage_bounds(equal.size * (2 if pair else 1))
            self.assertEqual(LosslessBF16(equal, equal if pair else None).nbytes, low)
            self.assertEqual(LosslessBF16(wide, wide if pair else None).nbytes, high)

    def test_nonconsecutive_raw_groups(self):
        for groups in (1, 7, 128, 257, 4097):
            w = (mx.arange(1, groups + 1)[:, None] * mx.ones((1, 128))).astype(mx.bfloat16)
            w[::3, 0] = 2.0**-80
            w[-1, -1] = 2.0**-96
            op = LosslessBF16(w)
            x = mx.arange(128).astype(mx.bfloat16)
            self.assertTrue(mx.array_equal(op(x), x @ w.T).item())
            for i in (0, 127):
                basis = (mx.arange(128) == i).astype(mx.bfloat16)
                self.assertTrue(mx.array_equal(op(basis), w[:, i]).item())

    def test_mixed_batch_matches_independent_preparation(self):
        mx.random.seed(281)
        w = mx.random.normal((257, 256)).astype(mx.bfloat16)
        u = mx.random.normal((257, 256)).astype(mx.bfloat16)
        w[::7, 0] = 0
        u[::11, 29] = 2.0**-53
        narrow = mx.ones((3, 128), mx.bfloat16)
        wide = mx.stack([mx.zeros(128), mx.ones(128)]).reshape(1, -1).astype(mx.bfloat16)
        wide[0, 0] = 3
        entries = [(w, u), (u, w), w, narrow, wide, (narrow, -narrow), w[:, ::2]]
        batch = LosslessBF16.prepare_many(iter(entries))
        for entry, actual in zip(entries, batch, strict=True):
            expected = LosslessBF16(*entry) if isinstance(entry, tuple) else LosslessBF16(entry)
            x = mx.random.normal((1, 1, expected.k)).astype(mx.bfloat16)
            self.assertEqual(actual.nbytes, expected.nbytes)
            self.assertTrue(mx.array_equal(actual(x), expected(x)).item())
        self.assertEqual(LosslessBF16.prepare_many([]), [])
        for bad in (u.T, (w,), (w, None), (w, narrow), (w, u, w), (1, 2)):
            with self.assertRaises(ValueError):
                LosslessBF16.prepare_many([w, bad])

    def test_direct_pair_layout_with_every_bf16_pattern(self):
        # The two sources include signed zeros, subnormals and NaN payloads.
        # Read back the storage as integers because arithmetic can change them.
        bits = mx.arange(65537, dtype=mx.uint32).astype(mx.uint16)
        gate = bits[:-1].reshape(256, 256)
        up = bits[1:].reshape(256, 256)
        up[::3, 0] = up[::3, 0] ^ 0x7800
        gate[-1, -1] = 0
        interleaved = mx.stack((gate, up), axis=1).reshape(-1, 256)
        expected = LosslessBF16(interleaved.view(mx.bfloat16))
        actual = LosslessBF16(gate.view(mx.bfloat16), up.view(mx.bfloat16))
        self.assertEqual(actual.nbytes, expected.nbytes)
        self.assertEqual(actual._bindings.keys(), expected._bindings.keys())
        for key, a in actual._bindings.items():
            b = expected._bindings[key]
            self.assertTrue(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item(), key)

    def test_shared_fallback_uses_interleaved_source_rows(self):
        mx.random.seed(108)
        for n, k in ((7, 128), (17, 256), (512, 2048), (65537, 128)):
            gate = mx.random.normal((k, n)).astype(mx.bfloat16).T
            up = mx.random.normal((n, k)).astype(mx.bfloat16)
            gate[::2, ::128] = 0
            up[1::3, -1] = 2.0**-90
            x = mx.random.normal((2, k)).astype(mx.bfloat16)
            for w in (gate, (gate, up), (up, gate)):
                with self.subTest(n=n, k=k, paired=isinstance(w, tuple)):
                    compact, = LosslessBF16.prepare_many([w])
                    shared, = LosslessBF16.prepare_many([w], share_weights=True)
                    self.assertTrue(shared.share_weights)
                    self.assertFalse(compact.share_weights)
                    self.assertEqual(shared.nbytes, 193 * (n * k // 128) * (2 if shared.paired else 1))
                    self.assertTrue(mx.array_equal(shared(x), compact(x)).item())
        self.assertEqual(LosslessBF16.prepare_many([], share_weights=True), [])

    def test_shared_byte_marker_and_signed_bases(self):
        w = mx.full((256, 128), 0x7f, dtype=mx.uint16)
        bits = (w | (mx.arange(256, dtype=mx.uint16)[:, None] << 7)).astype(mx.uint16)
        proj = LosslessBF16(bits.view(mx.bfloat16), share_weights=True)
        self.assertEqual(proj._bindings["descriptors"].tolist(), list(range(256)))
        # Force every group down the original-weights path.
        mixed = mx.ones((29, 256), mx.bfloat16)
        mixed[:, ::128] = 0
        proj = LosslessBF16(mixed, share_weights=True)
        self.assertTrue(mx.array_equal(proj(mx.eye(256, dtype=mixed.dtype)), mixed.T).item())

    def test_exponents(self):
        mx.random.seed(192)
        for k, n in ((128, 17), (1024, 3072), (2048, 512), (2048, 6144)):
            gate, up = [(mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16) for _ in range(2)]
            x = mx.random.normal((1, 1, k)).astype(mx.bfloat16)
            gate[1, 3] = 2.0**-100
            gate[2] = 0
            up[0, 9] = -2.0**-64
            up[-1] = -0.125
            single = LosslessBF16(gate)
            both = LosslessBF16(gate, up)
            expected = x @ gate.T
            self.assertTrue(mx.array_equal(single(x), expected).item())
            self.assertTrue(mx.array_equal(both(x), nn.silu(expected) * (x @ up.T)).item())
