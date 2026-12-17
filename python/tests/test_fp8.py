"""Separate gate, up and down experts against BF16 gather_mm."""
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import metalinfer as mi
from metalinfer._moe import _block_project
from metalinfer import _moe


def expand(w, s):
    e, n, k = w.shape
    v = mx.from_fp8(w, mx.float32).reshape(e, n // 128, 128, k // 128, 128)
    return (v * s[:, :, None, :, None]).reshape(w.shape).astype(mx.bfloat16)


class TestBlockFP8(unittest.TestCase):
    def test_direct_and_shared_match_preexpanded_weights(self):
        mx.random.seed(2309)
        for k, h, route in ((128, 128, [[0]]), (256, 384, [[1, 2], [0, 1]]),
                            (2048, 512, [[2, 0, 1], [1, 2, 1], [0, 0, 1]])):
            ids = mx.array(route, mx.uint32)
            x = mx.random.normal((len(route), k)).astype(mx.bfloat16)
            e = max(map(max, route)) + 1

            def weights(n, width):
                raw = mx.to_fp8(mx.random.normal((e, n, width)) * 80)
                s = mx.random.uniform(0.0001, 0.002, (e, n // 128, width // 128))
                return raw, s, expand(raw, s)

            g, gs, gate = weights(h, k)
            u, us, up = weights(h, k)
            d, ds, down = weights(k, h)
            a = mx.gather_mm(x[:, None, None], gate.swapaxes(1, 2), rhs_indices=ids)
            b = mx.gather_mm(x[:, None, None], up.swapaxes(1, 2), rhs_indices=ids)
            expected_act = nn.silu(a) * b
            act = _block_project(x, ids, g, gs, u, us, tile=2)
            self.assertTrue(mx.array_equal(act, expected_act.reshape(-1, h)).item(), (k, h))
            ref = mx.gather_mm(expected_act, down.swapaxes(1, 2), rhs_indices=ids)
            self.assertTrue(mx.array_equal(mi.bf16_swiglu_down(x, gate, up, down, ids), ref).item())
            for routing in ("direct", "shared"):
                fp8 = mi.block_fp8_swiglu_down(x, g, gs, u, us, d, ds, ids, routing=routing)
                bf16 = mi.bf16_swiglu_down(x, gate, up, down, ids, routing=routing)
                wide = mi.block_fp8_swiglu_down(x, g, gs, u, us, d, ds, ids, routing=routing, vectorized=True)
                for got in (fp8, bf16, wide):
                    self.assertEqual(got.shape, (len(route), len(route[0]), 1, k))
                    self.assertTrue(mx.array_equal(got, ref).item(), (k, h, routing))

    def test_vectorized_fp8_all_finite_codes(self):
        # A one-hot activation selects every code in each byte position.
        codes = mx.arange(256, dtype=mx.uint32).astype(mx.uint8)
        codes = mx.where((codes & 127) == 127, mx.array(0, mx.uint8), codes)
        w = mx.broadcast_to(codes[None, :, None], (1, 256, 128))
        scales = mx.array([[[0.00034], [0.00164]]])
        ids = mx.zeros((4, 1), mx.uint32)
        x = mx.eye(128, dtype=mx.bfloat16)[:4]
        out = _block_project(x, ids, w, scales, tile=4, vectorized=True)
        self.assertTrue(mx.array_equal(out[:, 0, 0], expand(w, scales)[0, :, :4].T).item())

    def test_automatic_bf16_routing(self):
        # Build lazy calls to avoid materializing a full bank in the test suite.
        gate = mx.zeros((160, 512, 2048), mx.bfloat16)
        down = gate.swapaxes(1, 2)
        for arch, rows, routing, grouped in (
                ("applegpu_g17d", 8, "auto", True), ("other", 8, "auto", False),
                ("applegpu_g17d", 1, "auto", False), ("applegpu_g17d", 8, "direct", False)):
            x = mx.zeros((rows, 2048), mx.bfloat16)
            ids = mx.zeros((rows, 16), mx.uint32)
            with patch.object(_moe, "architecture", return_value=arch), \
                 patch.object(_moe, "_route", wraps=_moe._route) as plan:
                mi.bf16_swiglu_down(x, gate, gate, down, ids, routing=routing)
                self.assertEqual(plan.called, grouped and mx.__version__ == "0.32.5")

    def test_automatic_fp8_routing_and_decoder(self):
        gate = mx.zeros((256, 512, 2048), mx.uint8)
        scales = mx.ones((256, 4, 16))
        down, ds = gate.swapaxes(1, 2), scales.swapaxes(1, 2)
        for arch, version, rows, top_k, options, grouped, vectorized in (
                ("applegpu_g17d", "0.32.5", 8, 8, {}, True, True),
                ("applegpu_g17d", "0.32.5", 8, 8, dict(vectorized=False), True, False),
                ("applegpu_g17d", "0.32.5", 8, 8, dict(routing="direct"), False, False),
                ("applegpu_g17d", "0.32.5", 8, 8, dict(routing="shared"), True, False),
                ("applegpu_g17d", "0.32.5", 1, 8, {}, False, False),
                ("applegpu_g17d", "0.32.5", 8, 4, {}, False, False),
                ("applegpu_g17d", "other", 8, 8, {}, False, False),
                ("other", "0.32.5", 8, 8, {}, False, False)):
            x = mx.zeros((rows, 2048), mx.bfloat16)
            ids = mx.zeros((rows, top_k), mx.uint32)
            with patch.object(_moe, "architecture", return_value=arch), patch.object(mx, "__version__", version), \
                 patch.object(_moe, "_block_project") as project:
                mi.block_fp8_swiglu_down(x, gate, scales, gate, scales, down, ds, ids, **options)
                self.assertEqual(project.call_count, 2)
                for call in project.call_args_list:
                    self.assertEqual(call.kwargs["plan"] is not None, grouped)
                    self.assertIs(call.kwargs["vectorized"], vectorized)

    def test_invalid_metadata(self):
        x = mx.ones((1, 128), mx.bfloat16)
        w = mx.ones((1, 128, 128), mx.uint8)
        s = mx.ones((1, 1, 1), mx.float32)
        ids = mx.zeros((1, 1), mx.uint32)
        with self.assertRaises(ValueError):
            mi.bf16_swiglu_down(x, w, w, w, ids)
        with self.assertRaises(ValueError):
            mi.block_fp8_swiglu_down(x, w, s, w, s, w, s, ids, vectorized=1)
        with self.assertRaises(ValueError):
            mi.block_fp8_swiglu_down(x, w, s, w, s, w, s, ids, routing="unknown")
        for i, t in ((0, x.astype(mx.float32)), (1, w[:, :127]), (2, s.astype(mx.bfloat16)),
                     (3, w.astype(mx.uint32)), (4, s.squeeze()), (5, w[0]), (6, s[:, :, :0]),
                     (7, ids.astype(mx.float32)), (7, ids[0])):
            inputs = [x, w, s, w, s, w, s, ids]
            inputs[i] = t
            with self.assertRaises(ValueError):
                mi.block_fp8_swiglu_down(*inputs)
