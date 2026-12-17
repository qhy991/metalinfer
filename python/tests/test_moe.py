"""Small routed projection checks, including shapes from Inkling-2-Small."""
import unittest
import mlx.core as mx
import metalinfer as mi


class TestExpertTiles(unittest.TestCase):
    def test_tail_rows_and_groups(self):
        mx.random.seed(917)
        for bits, gs, mode in [(4, 16, "nvfp4"), (4, 32, "mxfp4"), (8, 32, "mxfp8")]:
            fmt = dict(group_size=gs, bits=bits, mode=mode)
            for width, out, experts in ((gs, 1, 1), (2304, 11, 3), (4608, 14, 3)):
                x = (mx.random.normal((3, width)) * 0.1).astype(mx.bfloat16)
                w, s = mx.quantize((mx.random.normal((experts, out, width)) * 0.1).astype(x.dtype), **fmt)
                ids = mx.array([[0], [experts - 1], [0]], mx.int32)
                got = mi.moe_slot_m4_qmv(x, w, s, ids, experts, 1, bits=bits, group_size=gs)
                ref = mx.gather_qmm(x[:, None, None], w, s, rhs_indices=ids, **fmt)
                self.assertEqual(got.shape, (3, 1, 1, out))
                self.assertLess(mx.max(mx.abs(ref - got)).item(), 0.01)

    def test_direct_and_shared_routing(self):
        mx.random.seed(918)
        for e, k, h, route in ((1, 16, 16, [[0]]), (384, 32, 64, [[0, 383, 187, 66]]),
                               (5, 512, 96, [[0, 1], [1, 3], [2, 4], [0, 1], [0, 1], [0, 2]])):
            ids = mx.array(route, mx.uint32)
            x = (mx.random.normal((len(route), k)) * 0.1).astype(mx.bfloat16)
            fmt = dict(group_size=16, bits=4, mode="nvfp4")

            def quant(shape):
                return mx.quantize((mx.random.normal(shape) * 0.1).astype(x.dtype), **fmt)

            w, s = quant((e, h * 2, k))
            w2, s2 = quant((e, k, h))
            scales = mx.linspace(0.4, 1.4, e)
            opts = dict(gate_cap=4., up_cap=25., expert_scales=scales, scale_const=0.5)
            args = (x, w, s, w2, s2, ids)
            direct = mi.moe_m4_swiglu_down(*args, **opts, routing="direct")
            grouped = mi.moe_m4_swiglu_down(*args, **opts, routing="shared")
            self.assertTrue(mx.array_equal(direct, grouped).item())
            raw = mx.gather_qmm(x[:, None, None], w, s, rhs_indices=ids, **fmt)
            raw = (raw * (scales[ids] * 0.5).astype(x.dtype)[..., None, None]).astype(mx.float32)
            g, u = raw[..., ::2], raw[..., 1::2]
            act = ((mx.tanh(g / 4) * 4 * mx.sigmoid(g)) * (mx.tanh(u / 25) * 25)).astype(x.dtype)
            expected = mx.gather_qmm(act, w2, s2, rhs_indices=ids, **fmt)
            self.assertLess(mx.max(mx.abs(expected - grouped)).item(), 0.01)

    def test_reject_inconsistent_metadata(self):
        x = mx.ones((1, 16), mx.bfloat16)
        w = mx.ones((2, 13, 2), mx.uint32)
        s = mx.ones((2, 13, 1), mx.uint8)
        ids = mx.array([[0]], mx.uint32)
        for args in ((x, w, s, ids, 2, 2), (x, w, s, ids, 1, 1),
                     (x[:, :-1], w, s, ids, 2, 1), (x, w, s[:, :-1], ids, 2, 1),
                     (x, w, s, ids.astype(mx.float32), 2, 1)):
            with self.assertRaises(ValueError):
                mi.moe_slot_m4_qmv(*args)
        with self.assertRaises(ValueError):
            mi.moe_slot_m4_qmv(x, w, s, ids, 2, 1, plan=mx.zeros((1, 4), mx.uint32))
        with self.assertRaises(ValueError):
            mi.moe_slot_m4_qmv_swiglu(x, w, s, ids, 2, 1)
        with self.assertRaises(ValueError):
            mi.moe_slot_plan_m4(ids, 1025)

    def test_nvfp4_group_product_rounding(self):
        # BF16 inputs hide most one-ULP differences. Compare the F32 dots
        # before the final cast, with scale variation across groups.
        mx.random.seed(4783)
        fmt = dict(group_size=16, bits=4, mode="nvfp4")
        for k in (2304, 4608):
            x = mx.random.normal((3, k)).astype(mx.bfloat16).astype(mx.float32)
            values = mx.random.normal((2, 64, k))
            w, scales = mx.quantize(values, **fmt)
            ids = mx.array([[0, 1], [1, 0], [1, 0]], mx.uint32)
            y = mi.moe_slot_m4_qmv(x, w, scales, ids, 2, 2)
            stock = mx.gather_qmm(x[:, None, None], w, scales, rhs_indices=ids, **fmt)
            self.assertTrue(mx.array_equal(y, stock).item(), k)

    def test_fused_fp4_dot_preserves_pair_outputs(self):
        mx.random.seed(654)
        ids = mx.array([[0, 1], [1, 0], [0, 0], [0, 1], [0, 1], [1, 1]], mx.uint32)
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            for group, mode in ((16, "nvfp4"), (32, "mxfp4")):
                for width in (96, 512):
                    x = (mx.random.normal((6, width)) * 0.05).astype(dtype)

                    def quant(shape):
                        return mx.quantize((mx.random.normal(shape) * 0.05).astype(dtype),
                                           group_size=group, bits=4, mode=mode)

                    args = (x, *quant((2, 192, width)), *quant((2, width, 96)), ids)
                    a = mi.moe_m4_swiglu_down(*args, group_size=group, fused_dot=True)
                    b = mi.moe_m4_swiglu_down(*args, group_size=group, fused_dot=False)
                    self.assertTrue(mx.array_equal(a, b).item(), (dtype, group, width))
        with self.assertRaises(ValueError):
            mi.moe_m4_swiglu_down(*args, group_size=group, fused_dot="off")

    def test_affine_projection(self):
        mx.random.seed(399)
        ids = mx.array([[2, 0], [0, 1], [1, 0], [0, 1], [2, 0]], mx.uint32)
        for k, h in ((64, 64), (512, 128), (4608, 256), (256, 2304)):
            x = (mx.random.normal((5, k)) * 0.1).astype(mx.bfloat16)

            def q(shape):
                return mx.quantize((mx.random.normal(shape) * 0.1).astype(x.dtype), group_size=64, bits=4)

            w, s, b = q((3, 2 * h, k))
            dw, ds, db = q((3, k, h))
            args = (x, w, s, dw, ds, ids)
            opts = dict(group_size=64, gate_up_biases=b, down_biases=db, gate_cap=4, up_cap=25)
            z = mx.gather_qmm(x[:, None, None], w, s, b, rhs_indices=ids, group_size=64, bits=4)
            g, u = z[..., ::2].astype(mx.float32), z[..., 1::2].astype(mx.float32)
            act = ((mx.tanh(g / 4) * 4 * mx.sigmoid(g)) * (mx.tanh(u / 25) * 25)).astype(x.dtype)
            ref = mx.gather_qmm(act, dw, ds, db, rhs_indices=ids, group_size=64, bits=4)
            for mode in ("shared", "direct"):
                y = mi.moe_m4_swiglu_down(*args, **opts, routing=mode)
                self.assertTrue(mx.array_equal(y, ref).item(), (mode, k, h, mx.sum(y != ref).item()))
        for bad in (dict(down_biases=None), dict(group_size=16), dict(gate_up_biases=b[0]),
                    dict(expert_scales=mx.ones(3)), dict(scale_const=0.5)):
            with self.assertRaises(ValueError):
                mi.moe_m4_swiglu_down(*args, **(opts | bad))
