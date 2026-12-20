"""Stable token order and nucleus sampling checks."""
import unittest

import mlx.core as mx

from metalinfer import device, sample_topkp_gpu
from metalinfer._nucleus import _radix_order


class TestNucleus(unittest.TestCase):
    def test_radix_order(self):
        mx.random.seed(7)
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            for n in (1, 31, 255, 256, 257, 4099, 130560, 248100, 262144):
                with self.subTest(dtype=dtype, n=n):
                    special = mx.array([0., -0., -mx.inf, mx.inf, mx.nan, 0.], dtype=dtype)
                    random = mx.random.normal((n, 2)).astype(dtype)
                    rows = mx.concatenate([mx.broadcast_to(special[:, None], (6, 2)), random])[:n].T
                    self.assert_order(mx.concatenate([rows, mx.zeros((1, n), dtype)]))

    def test_all_bit_patterns(self):
        # An odd multiplier permutes the 65536 encodings, including
        # subnormals, signed zero, infinities and all NaN payloads.
        bits = (mx.arange(65536) * 31451).astype(mx.uint16)
        for dtype in (mx.bfloat16, mx.float16):
            self.assert_order(bits.view(dtype)[None])

    def test_fp32_neighboring_values_and_specials(self):
        # Every low 16-bit pattern occurs in positive and negative rows.
        low = mx.arange(65536, dtype=mx.uint32) * 31451 & 65535
        for high in (0, 0x3f800000, 0x7f800000, 0x80000000, 0xBF800000, 0xFF800000):
            bits = low | mx.array(high, mx.uint32)
            self.assert_order(bits.view(mx.float32)[None])

    def test_transpose_and_nonfinite(self):
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            self.assert_order(mx.full((2, 8195), mx.nan, dtype))
            self.assert_order(mx.arange(2049 * 4).reshape(2049, 4).astype(dtype).T)

    def test_subnormals_at_zero(self):
        for raw, dtype, sign, first_normal in (
                (mx.uint32, mx.float32, 1 << 31, 1 << 23),
                (mx.uint16, mx.bfloat16, 1 << 15, 1 << 7),
                (mx.uint16, mx.float16, 1 << 15, 1 << 10)):
            x = mx.array([[sign, 0, 1, sign + 1, first_normal - 1, sign + first_normal - 1,
                           first_normal, sign + first_normal]], raw).view(dtype)
            self.assert_order(x)
            expected = ([6, 4, 2, 0, 1, 3, 5, 7] if dtype == mx.float16 else [6, 0, 1, 2, 3, 4, 5, 7])
            self.assertEqual(_radix_order(x).tolist()[0], expected)

    def assert_order(self, x):
        cleaned = mx.where(mx.isfinite(x), x.astype(mx.float32), -mx.inf)
        order = _radix_order(x)
        self.assertEqual(order.dtype, mx.uint32)
        self.assertTrue(mx.array_equal(order, mx.argsort(-cleaned, axis=-1)).item())

    def test_radix_limits(self):
        for x in (mx.ones((2, 3), mx.uint32), mx.ones((4,), mx.float16),
                  mx.ones((2, 262145), mx.bfloat16), mx.ones((0, 3), mx.float16)):
            with self.assertRaises(ValueError):
                _radix_order(x)

    def test_parallel_sampling(self):
        mx.random.seed(41)
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            for n in (1, 31, 33, 256, 1025, 2048, 4099, 130560, 248320):
                scores = mx.random.normal((n, 5)).astype(dtype).T
                x = mx.concatenate([
                    scores,
                    mx.zeros((1, n), dtype),
                    mx.full((1, n), mx.nan, dtype),
                    mx.where(mx.arange(n) % 3 == 1, scores[:1], -mx.inf),
                ])
                for seed, p, temp in ((123, 0.5, 0.7), (7, 0.95, 1.0),
                                      (0xdeadbeef_ffeeddcc, 0.999999999, 2.2)):
                    args = (x, seed, 0xfffffffc, temp, None, p)
                    with self.subTest(dtype=dtype, n=n, seed=seed):
                        expected = sample_topkp_gpu(*args, selection="full")
                        ids = sample_topkp_gpu(*args, selection="radix")
                        self.assertEqual(ids.dtype, mx.int32)
                        self.assertEqual(ids.tolist(), expected.tolist())

    def test_cutoff_and_ties(self):
        # Exactly 32, 1024, or 2048 equally likely tokens are eligible.
        scores = mx.zeros((65, 4096), mx.bfloat16)
        for count in (1, 32, 33, 1024, 2048, 2049, 4095):
            args = (scores, 123, 0, 1.0, None, count / 4096)
            ids = sample_topkp_gpu(*args, selection="radix")
            self.assertLess(mx.max(ids).item(), count)
            self.assertEqual(ids.tolist(), sample_topkp_gpu(*args, selection="full").tolist())

    def test_sparse_scores_and_nearby_cutoffs(self):
        # A tied group crosses both a 32-rank sum and a 256-key radix tile.
        # The finite IDs are interleaved with invalid values in each input.
        index = mx.arange(4097)
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            finite = mx.where(index % 11 == 0, 2.0, 1.0)
            sparse = mx.where(index % 5 == 0, -mx.inf, finite)
            rows = mx.stack([sparse, sparse[::-1], mx.where(index == 4096, 1., mx.nan)]).astype(dtype)
            for p, t in ((0.9, 0.7), (0.95, 0.6), (0.95, 1.0)):
                for delta in (-2 ** -24, 0.0, 2 ** -24):
                    args = (rows, 0x123456789abcdef, 0xffffffff, t, None, p + delta)
                    with self.subTest(dtype=dtype, p=p, temperature=t, delta=delta):
                        self.assertEqual(sample_topkp_gpu(*args, selection="radix").tolist(),
                                         sample_topkp_gpu(*args, selection="full").tolist())

    def test_fallback(self):
        for n, dtype, k in ((2049, mx.float32, 32), (4096, mx.bfloat16, 32),
                            (262145, mx.float16, None), (32, mx.float16, None)):
            args = (mx.zeros((n,), dtype), 42, 37, 0.6, k, 0.95)
            ids = sample_topkp_gpu(*args, selection="radix")
            self.assertEqual(ids.shape, ())
            self.assertEqual(ids.item(), sample_topkp_gpu(*args, selection="full").item())

    def test_exact_mass(self):
        from metalinfer._sampling import _topkp_stats

        mx.random.seed(401)
        for n in (2053, 130560, 151936, 248100, 248320, 262144):
            for dtype in (mx.float16, mx.bfloat16):
                z = mx.random.normal((8, n)).astype(dtype)
                x = mx.concatenate([z, mx.full((1, n), mx.nan, dtype)])
                for scale in (0.2, 1.0, 1.37, 16.0):
                    params = mx.array([scale, 0.95])
                    ref = _topkp_stats(x.astype(mx.float32), params)
                    got = _topkp_stats(x, params)
                    self.assertEqual(got.tolist(), ref.tolist(), (n, dtype, scale))

    def test_automatic_selection(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        from metalinfer import _sampling as sampling

        path = Path(__file__).resolve().parents[2] / "evidence/receipts/nucleus-g17d.json"
        profile = json.loads(path.read_bytes())
        qualified = {r["kernel"] for r in profile["results"]
                     if r["architecture"] == "applegpu_g17d" and r["mlx_version"] == "0.32.5"
                     and r["candidate"] == "sample_topkp_gpu radix" and r["recommendation"] == "candidate"}
        with patch("metalinfer.device.architecture", return_value="applegpu_g17d"), \
                patch.object(mx, "__version__", "0.32.5"):
            for n in device._PARALLEL_VOCABS:
                for dtype, name in ((mx.bfloat16, "bf16"), (mx.float16, "f16"), (mx.float32, "f32")):
                    for p, t in device._RADIX_SETTINGS:
                        for dist in ("normal", "peaked"):
                            self.assertIn(f"nucleus_r1_v{n}_{name}_p{p}_t{t}_{dist}", qualified)
                        self.assertEqual(sampling._topk_selection(
                            1, n, None, p, dtype, temperature=t), "radix")
            for args in ((2, 130560, None, 0.95, mx.bfloat16),
                         (1, 130560, 130560, 0.95, mx.bfloat16),
                         (1, 130560, None, 0.95, mx.int32),
                         (1, 130561, None, 0.95, mx.float32),
                         (1, 130560, None, 0.9, mx.bfloat16),
                         (1, 248100, None, 0.93, mx.bfloat16)):
                self.assertEqual(sampling._topk_selection(*args), "full")
            target = (1, 130560, None, 0.95, mx.bfloat16)
            self.assertEqual(sampling._topk_selection(*target, temperature=0.8), "full")
            with patch("metalinfer.device.architecture", return_value="other"):
                self.assertEqual(sampling._topk_selection(*target), "full")
            with patch.object(mx, "__version__", "other"):
                self.assertEqual(sampling._topk_selection(*target), "full")
            with patch.object(sampling, "_radix_sample", wraps=sampling._radix_sample) as radix:
                x = mx.random.normal((130560,)).astype(mx.bfloat16)
                auto = sample_topkp_gpu(x, 42, top_p=0.95)
                full = sample_topkp_gpu(x, 42, top_p=0.95, selection="full")
                self.assertEqual(auto.item(), full.item())
                radix.assert_called_once()
