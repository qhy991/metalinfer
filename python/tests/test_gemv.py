"""Cover split-K reductions, small projections and non-aligned routes."""
import unittest

import mlx.core as mx
import metalinfer as mi


class TestGemv(unittest.TestCase):
    def test_split_k_and_tail_tiles(self):
        # Small integer operands make every partial sum and the F32 reference exact.
        mx.random.seed(11)
        for rows, n, k in ((1, 1, 1), (2, 5, 63), (4, 13, 65), (1, 16, 1024),
                           (16, 3, 135), (4, 19, 1043), (2, 31, 4608)):
            w = mx.random.randint(-2, 3, (n, k)).astype(mx.bfloat16)
            x = mx.random.randint(-2, 3, (rows, k)).astype(mx.bfloat16)
            expected = x.astype(mx.float32) @ w.astype(mx.float32).T
            y = mi.multirow_gemv(w, x, auto_fallback=False)
            router = mi.multirow_gemv_router16(w, x)
            self.assertTrue(mx.array_equal(y, expected.astype(w.dtype)).item(), (rows, n, k))
            self.assertTrue(mx.array_equal(router, expected).item(), (rows, n, k))

    def test_decode_rounding_matches_individual_rows(self):
        mx.random.seed(4413)
        for n, k, dtype in ((5, 63, mx.float32), (13, 65, mx.float16), (16, 1024, mx.bfloat16),
                            (19, 1043, mx.float32), (4096, 256, mx.bfloat16)):
            with self.subTest(n=n, k=k, dtype=dtype):
                x = mx.random.normal((3, 2, k)).astype(dtype)
                w = mx.random.normal((n, k)).astype(dtype)

                def project(rows, weights):
                    return mx.concatenate([rows[i:i + 1] @ weights.T for i in range(len(rows))])

                refs = [project(rows, w) for rows in x]
                self.assertTrue(mx.array_equal(mi.multirow_gemv(w, x[0]), refs[0]).item())
                a, b, c = n // 3, n // 2, 3 * n // 4
                expected = mx.concatenate([refs[0][:, :a], refs[1][:, a:b], refs[2][:, b:c], refs[0][:, c:]], axis=1)
                self.assertTrue(mx.array_equal(mi.multirow_gemv_qkv3(w, x, a, b, c), expected).item())
                wb, xf = w.astype(mx.bfloat16), x[0].astype(mx.float32)
                exact = project(xf, wb.astype(mx.float32))
                self.assertTrue(mx.array_equal(mi.multirow_gemv_router16(wb, xf), exact).item())

    def test_unaligned_qkv_routes(self):
        for rows in (1, 4, 17):
            for n, k, splits in ((15, 1024, (5, 9, 13)), (13, 71, (4, 8, 12)),
                                  (7, 33, (1, 1, 7)), (16, 1024, (8, 12, 16))):
                x = mx.broadcast_to(mx.arange(1, 4)[:, None, None], (3, rows, k)).astype(mx.float32)
                w = mx.ones((n, k))
                y = mi.multirow_gemv_qkv3(w, x, *splits, auto_fallback=rows > 16)
                a, b, c = splits
                ref = [k] * a + [2*k] * (b-a) + [3*k] * (c-b) + [k] * (n-c)
                self.assertEqual(y.tolist(), [ref] * rows)

    def test_input_contract(self):
        w = mx.ones((12, 128))
        for x in (mx.ones((0, 128)), mx.ones((1, 1, 128)), mx.ones((10,))):
            with self.assertRaises(ValueError):
                mi.multirow_gemv(w, x)
        for splits in ((-1, 4, 12), (8, 4, 12), (4, 8, 13)):
            with self.assertRaises(ValueError):
                mi.multirow_gemv_qkv3(w, mx.ones((3, 1, 128)), *splits)


class TestSwiGLUGemv(unittest.TestCase):
    def test_per_row_projection(self):
        import mlx.nn as nn
        mx.random.seed(643)
        for shape, n, k in [((128,), 1, 128), ((1, 1, 1024), 3584, 1024),
                            ((1, 1024), 3072, 1024), ((5, 256), 127, 256),
                            ((1, 1, 2048), 6144, 2048)]:
            x = mx.random.normal(shape).astype(mx.bfloat16)
            gate = (mx.random.normal((n, k)) * 0.03).astype(x.dtype)
            up = (mx.random.normal((n, k)) * 0.03).astype(x.dtype)
            rows = x.reshape(-1, k)
            # GEMM can use a different reduction order. These are individual GEMVs.
            expected = mx.concatenate([
                nn.silu(rows[i:i+1] @ gate.T) * (rows[i:i+1] @ up.T) for i in range(len(rows))
            ])
            got = mi.swiglu_gemv(gate, up, x)
            self.assertEqual(got.shape, (*shape[:-1], n))
            self.assertEqual(got.dtype, mx.bfloat16)
            self.assertTrue(mx.array_equal(got.reshape(-1, n), expected).item())

    def test_unaligned_slices_and_short_final_tile(self):
        import mlx.nn as nn

        def offset_view(a, offset):
            buf = mx.concatenate([mx.zeros((offset,), dtype=a.dtype), a.flatten()])
            mx.eval(buf)
            return buf[offset:].reshape(a.shape)

        mx.random.seed(644)
        for k in (128, 384, 640, 2048):
            gate, up = [(mx.random.normal((131, k)) / 32).astype(mx.bfloat16) for _ in range(2)]
            x = mx.random.normal((1, k)).astype(mx.bfloat16)
            expected = nn.silu(x @ gate.T) * (x @ up.T)
            got = mi.swiglu_gemv(offset_view(gate, 1), offset_view(up, 2), offset_view(x, 3))
            self.assertTrue(mx.array_equal(got, expected).item(), k)

    def test_invalid(self):
        w = mx.ones((8, 128), mx.bfloat16)
        x = w[0]
        for args in ((w, w[:-1], x), (w, w, x[:-1]), (w, w, x.astype(mx.float32)),
                     (w[:, :64], w[:, :64], x[:64])):
            with self.assertRaises(ValueError):
                mi.swiglu_gemv(*args)
