"""Numerical checks for half-split Q/K normalization with strided inputs."""
import unittest

import mlx.core as mx
import mlx.nn as nn

from metalinfer import project_qk_norm_rope, split_qk_norm_rope
from metalinfer._rope import _can_project_qk


class TestSplitRoPE(unittest.TestCase):
    def test_projection_tiles(self):
        mx.random.seed(206)
        cases = [(64, 64, 4, 2), (256, 1024, 16, 8), (128, 4096, 32, 8)]
        self.assertFalse(_can_project_qk(1, 128, 4096, 32, 8, 128))
        self.assertFalse(_can_project_qk(1, 1024, 5120, 64, 8, 128))
        cases.extend((m, k, h, 8) for m, k, h in [(4096, 4096, 32), (2048, 5120, 64), (4096, 5120, 64)]
                     if _can_project_qk(1, m, k, h, 8, 128))
        for length, k, hq, hk in cases:
            def bf(*shape):
                return mx.random.normal(shape).astype(mx.bfloat16)
            x = bf(1, length, k)
            q, key, wq, wk = bf(hq * 128, k), bf(hk * 128, k), bf(128), bf(128)
            rope = nn.RoPE(128, traditional=False, base=1e6)
            basis = mx.concatenate([mx.ones(64), mx.zeros(64)])
            table = rope(mx.broadcast_to(basis, (1, 1, length, 128)), offset=716)[0, 0]
            a, b = project_qk_norm_rope(x, q, key, wq, wk, table)
            for p, w, got in [(q, wq, a), (key, wk, b)]:
                rows = (x @ p.T).reshape(1, length, -1, 128)
                ref = rope(mx.fast.rms_norm(rows, w, 1e-6).swapaxes(1, 2), offset=716)
                self.assertEqual(got.shape, ref.shape)
                self.assertTrue(mx.array_equal(got, ref).item(), (length, k, mx.sum(got != ref).item()))

    def test_batched_partial_projection(self):
        x = mx.random.normal((2, 17, 256)).astype(mx.bfloat16)
        w = mx.random.normal((256, 384)).astype(mx.bfloat16).T
        norm = mx.ones(128, mx.bfloat16)
        table = mx.random.normal((17, 64))
        a, b = project_qk_norm_rope(x, w, w[:128], norm, norm, table)
        q, k = [(x @ p.T).reshape(2, 17, -1, 128) for p in (w, w[:128])]
        ref = split_qk_norm_rope(q, k, norm, norm, table)
        for got, expected in zip((a, b), ref, strict=True):
            self.assertTrue(mx.array_equal(got, expected).item())
        for i, bad in [(0, x[0]), (1, w[:-1]), (2, w[:256]), (2, w[:, :-1]),
                       (3, norm[:-1]), (4, norm.astype(mx.float32)), (5, table[:5])]:
            args = [x, w, w[:128], norm, norm, table]
            args[i] = bad
            with self.assertRaises(ValueError):
                project_qk_norm_rope(*args)

    def test_bf16_rounding_and_strides(self):
        mx.random.seed(176)
        for b, length, hq, hkv, dim, rot, start, eps in (
            (1, 1, 16, 8, 128, 128, 0, 1e-6),
            (1, 129, 16, 8, 128, 128, 2048, 1e-6),
            (1, 511, 8, 2, 256, 64, 1023, 1e-6),
            (2, 17, 3, 1, 128, 64, 73100, 1e-5),
            (2, 37, 4, 4, 256, 128, 1, 1e-6),
        ):
            with self.subTest(dim=dim, rot=rot, start=start, length=length):
                def bf(*shape):
                    return mx.random.normal(shape).astype(mx.bfloat16)
                q = bf(b, length, hq, 2 * dim)[..., :dim]
                k = bf(b, hkv, length, dim).transpose(0, 2, 1, 3)
                wq, wk = bf(dim * 2)[::2], bf(dim)
                rope = nn.RoPE(rot, traditional=False, base=1e6 if dim == 128 else 1e7)
                basis = mx.concatenate([mx.ones(rot // 2), mx.zeros(rot // 2)])
                angles = rope(mx.broadcast_to(basis, (1, 1, 2 * length, rot)), offset=start)
                coeff = angles[0, 0, :length]
                for table in (coeff, mx.repeat(coeff, 2, axis=-1)[:, ::2]):
                    yq, yk = split_qk_norm_rope(q, k, wq, wk, table, eps=eps)
                    for x, w, y in ((q, wq, yq), (k, wk, yk)):
                        norm = mx.fast.rms_norm(x, w, eps).transpose(0, 2, 1, 3)
                        ref = rope(norm, offset=start)
                        self.assertEqual(y.shape, ref.shape)
                        self.assertEqual(y.dtype, ref.dtype)
                        self.assertTrue(mx.array_equal(y, ref).item(), mx.sum(y != ref).item())

    def test_bad_inputs(self):
        x = mx.ones((1, 4, 3, 128), mx.bfloat16)
        w = mx.ones((128,), mx.bfloat16)
        table = mx.ones((4, 128))
        for q, k, wt, t in ((x, x, w, table[:2]), (x, x, w[:64], table),
                            (x, x[:, :, :2], w, table), (x, x, w, table.astype(mx.bfloat16)),
                            (x[0], x, w, table), (x, x.astype(mx.float32), w, table)):
            with self.assertRaises(ValueError):
                split_qk_norm_rope(q, k, wt, w, t)
        with self.assertRaises(ValueError):
            split_qk_norm_rope(x, x, w, w, table, eps=0.0)
