import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

import metalinfer as mi
from metalinfer import _projections
from metalinfer import ops
from metalinfer.device import architecture


class TestMPP(unittest.TestCase):
    @patch("metalinfer.device.architecture", return_value="applegpu_g17d")
    def test_encoder_tiling_applies_only_to_measured_layouts(self, arch):
        self.assertEqual(_projections.swiglu_stripe(1024, 12288, 4096), 16)
        self.assertEqual(_projections.swiglu_stripe(2048, 25600, 5120), 32)
        for dims in [(128, 25600, 5120), (1024, 6144, 2048), (320, 12288, 4096)]:
            self.assertEqual(_projections.swiglu_stripe(*dims), 1)
        arch.return_value = ""
        self.assertEqual(_projections.swiglu_stripe(1024, 12288, 4096), 1)

    def test_invalid_shapes(self):
        w = mx.ones((128, 64), mx.bfloat16)
        x = mx.ones((64, 64), mx.bfloat16)
        for g, u, a in [(w, w[:64], x), (w, w, x[:53]), (w, w, x.T[:, :32]),
                        (w[:48], w[:48], x), (w, w, x.astype(mx.float32))]:
            with self.assertRaises(ValueError):
                mi.mpp_swiglu_gemm(g, u, a)

    @unittest.skipUnless(architecture() == "applegpu_g17d", "requires a qualified Metal 4 device")
    def test_prefill_projection(self):
        mx.random.seed(739)
        for shape, n in [((64, 64), 64), ((2, 128, 256), 128), ((1, 512, 1024), 3584),
                         ((2048, 128), 256)]:
            k = shape[-1]
            gate, up = (mx.random.normal((n, k)) / k**0.5).astype(mx.bfloat16), \
                       (mx.random.normal((n, k)) / k**0.5).astype(mx.bfloat16)
            x = mx.random.normal(shape).astype(mx.bfloat16)
            ref = nn.silu(x @ gate.T) * (x @ up.T)
            got = mi.mpp_swiglu_gemm(gate, up, x)
            self.assertEqual(got.shape, (*shape[:-1], n))
            self.assertTrue(mx.array_equal(got, ref).item(), (shape, n, mx.sum(got != ref).item()))
            for stripe in (2, 4, 8, 16, 32):
                if x.size // k % (64 * stripe) == 0:
                    got = ops._mpp_swiglu_gemm(gate, up, x, stripe)
                    self.assertTrue(mx.array_equal(got, ref).item(), (shape, n, stripe))
