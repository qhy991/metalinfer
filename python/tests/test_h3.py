"""MiniMax-H3 operator boundaries on Apple Silicon."""
import unittest

import mlx.core as mx

import metalinfer as mi


def reference(qkv, qw, kw, cos, sin, heads, grouped, eps):
    length, half = cos.shape
    shape = (length, heads, 3, 128) if grouped else (length, 3, heads, 128)
    axis = 2 if grouped else 1
    q, k, v = [t.squeeze(axis) for t in mx.split(qkv.reshape(shape), 3, axis=axis)]
    c, s = (t[:, None].astype(mx.float32) for t in (cos, sin))

    def rotate(x, w):
        x = mx.fast.rms_norm(x, w, eps).astype(mx.float32)
        a, b = x[..., :half], x[..., half:2 * half]
        return mx.concatenate((a * c - b * s, b * c + a * s, x[..., 2 * half:]), axis=-1).astype(mx.bfloat16)

    return rotate(q, qw), rotate(k, kw), v


class TestH3(unittest.TestCase):
    def test_parallel_qkv(self):
        mx.random.seed(314)
        for heads, half in ((1, 4), (3, 16), (5, 32), (24, 48), (56, 64)):
            for grouped in (False, True):
                with self.subTest(heads=heads, half=half, grouped=grouped):
                    n = 13
                    xs = [mx.random.normal(shape).astype(mx.bfloat16)
                          for shape in ((n, heads * 384), (128,), (128,), (n, half), (n, half))]
                    result = mi.h3_qkv_rope_bf16(*xs, num_heads=heads, grouped=grouped, norm_mode="mlx", eps=1e-5)
                    for got, want in zip(result, reference(*xs, heads, grouped, 1e-5)):
                        self.assertTrue(mx.array_equal(got, want).item(), mx.sum(got != want).item())

    def test_qkv_invalid_metadata(self):
        w = mx.ones((128,), mx.bfloat16)
        c = mx.ones((2, 64), mx.bfloat16)
        x = mx.ones((2, 384), mx.bfloat16)
        for args in ((x, w, w[:-1], c, c), (x, w, w, c, c[:1]),
                     (x, w, w, w, w), (x, w, w, c[:, :0], c[:, :0]), (x[:0], w, w, c, c)):
            with self.assertRaises(ValueError):
                mi.h3_qkv_rope_bf16(*args, num_heads=1)
        with self.assertRaises(ValueError):
            mi.h3_qkv_rope_bf16(x, w, w, c[:, :7], c[:, :7], num_heads=1, norm_mode="mlx")
        for options in (dict(eps=0), dict(grouped=3), dict(norm_mode="unknown")):
            with self.assertRaises(ValueError):
                mi.h3_qkv_rope_bf16(x, w, w, c, c, num_heads=1, **options)

    def test_quantization_matches_two_dispatches(self):
        mx.random.seed(790)
        for width in (1, 17, 256, 257, 2688, 5376):
            with self.subTest(width=width):
                x, b, gm, w, nm = [mx.random.normal(shape).astype(mx.bfloat16)
                                   for shape in ((5, width), (5, width), (2, 6, width),
                                                 (width,), (2, 6, width))]
                inputs = (x, b, gm, mx.array([0, 1, 1, 0, 1]), w, nm)
                options = dict(gate_slot=0, shift_slot=2, scale_slot=5, eps=1e-5)
                r, y = mi.h3_gate_adaln_bf16(*inputs, **options)
                fused = mi.h3_gate_adaln_quantize_int8(*inputs, **options)
                for got, want in zip(fused, (r, *mi.h3_quantize_bf16_int8_rows(y)), strict=True):
                    self.assertTrue(mx.array_equal(got, want).item())
                zeroes, scales = mi.h3_quantize_bf16_int8_rows(mx.zeros_like(y))
                self.assertEqual(mx.max(mx.abs(zeroes)).item(), 0)
                self.assertTrue(mx.allclose(scales, mx.full((5,), 1 / 127)).item())

    def test_invalid_adaln_metadata(self):
        x = mx.ones((3, 128))
        w = mx.ones(128)
        mod = mx.ones((1, 6, 128))
        ids = mx.zeros(3, dtype=mx.uint32)
        for op in (mi.h3_gate_adaln_bf16, mi.h3_gate_adaln_quantize_int8):
            for args in ((x, x, mod, ids[:1], w, mod), (x, x, mod, ids, w[:-1], mod),
                         (x, x, mod, ids, w, mod[:, :3]), (x, x, x, ids, w, x)):
                with self.assertRaises(ValueError):
                    op(*args)
            for options in (dict(gate_slot=-1), dict(shift_slot=6), dict(scale_slot=0.5),
                            dict(eps=float("nan"))):
                with self.assertRaises(ValueError):
                    op(x, x, mod, ids, w, mod, **options)
