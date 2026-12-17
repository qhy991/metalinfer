"""Compare token selection with a full BF16 projection and MLX argmax."""
import unittest
from unittest.mock import patch

import mlx.core as mx
import metalinfer as mi


class TestGreedyHead(unittest.TestCase):
    def test_default_fallback_and_validation(self):
        w = mx.ones((23, 128), mx.bfloat16)
        head = mi.GreedyHead(w)
        self.assertEqual(head.nbytes, 0)
        self.assertFalse(head.screened)
        self.assertEqual(head(w[0]).item(), 0)
        self.assertEqual(head(w[:3]).tolist(), [0, 0, 0])
        with self.assertRaises(ValueError):
            mi.GreedyHead(w, implementation="scan")
        with self.assertRaises(ValueError):
            mi.GreedyHead(w, group_columns=1)
        with self.assertRaises(ValueError):
            mi.GreedyHead(w, implementation="screen")
        for x in (w[0], w.astype(mx.float32), w[:0]):
            with self.assertRaises(ValueError):
                mi.GreedyHead(x)
        for x in (w[:, :127], w.astype(mx.float32), w[:0]):
            with self.assertRaises(ValueError):
                head(x)
        with patch("metalinfer._greedy.architecture", return_value="other"):
            self.assertFalse(mi.GreedyHead(mx.zeros((151936, 1024), mx.bfloat16)).screened)


@unittest.skipUnless(mi.architecture() == "applegpu_g17d" and mx.__version__ == "0.32.5",
                     "requires the qualified BF16 reduction order")
class TestScreen(unittest.TestCase):
    def check_ids(self, head, w, x):
        expected = mx.argmax(x @ w.T, axis=-1)
        got = head(x)
        self.assertEqual(got.dtype, expected.dtype)
        self.assertEqual(got.shape, expected.shape)
        self.assertTrue(mx.array_equal(got, expected).item(), (got.tolist(), expected.tolist()))

    def test_compact_bounds(self):
        from metalinfer._greedy import _compact_bounds

        mx.random.seed(27)
        for h in (1024, 2048):
            w = (mx.random.normal((4111, h)) / 32).astype(mx.bfloat16)
            x = mx.random.normal((h,)).astype(mx.bfloat16)
            ref = w.astype(mx.float32) @ x.astype(mx.float32)
            head = mi.GreedyHead(w, implementation="screen")
            upper, threshold = _compact_bounds(x, w, head._params)
            self.assertTrue(mx.all(upper >= ref).item())
            self.assertLess(threshold.item(), mx.max(ref).item())
            for row in (x, w[4], w[-1], -w[7], mx.zeros_like(x)):
                self.check_ids(head, w, row)

    def test_both_widths_and_partial_tiles(self):
        mx.random.seed(184)
        for v, h in [(4097, 1024), (4142, 2048)]:
            w = (mx.random.normal((v, h)) / 32).astype(mx.bfloat16)
            head = mi.GreedyHead(w, implementation="screen")
            self.assertTrue(head.screened)
            self.assertEqual(head.bits, 4 if h == 1024 else 5)
            self.assertEqual(head.nbytes, v*h*head.bits//8 + 6*v*h//64 + 65536*4 + 4*v)
            x = mx.random.normal((3, h)).astype(w.dtype)
            for y in (x, x[0], x[-1:][None], w[42], w[-1], -w[27], mx.zeros_like(x[0])):
                self.check_ids(head, w, y)
            count, ids, _ = head._candidates(w[42])
            self.assertLess(count.item(), v)
            self.assertIn(42, ids[:count.item()].tolist())

    def test_column_groups_preserve_original_projection(self):
        from metalinfer._greedy import _compact_bounds

        mx.random.seed(129)
        for h in (1024, 2048):
            spread = mx.exp(mx.random.normal((h,)))
            w = (mx.random.normal((4301, h)) * spread).astype(mx.bfloat16)
            x = (mx.random.normal((h,)) / spread).astype(mx.bfloat16)
            head = mi.GreedyHead(w, implementation="screen", group_columns=True)
            self.assertTrue(head.grouped)
            upper, _ = _compact_bounds(x, w, head._params, head._order)
            self.assertTrue(mx.all(upper >= w.astype(mx.float32) @ x.astype(mx.float32)).item())
            for row in (x, -x, w[-1], w[8], mx.zeros_like(x)):
                self.check_ids(head, w, row)

    def test_negative_scores_ties_and_all_candidates(self):
        v, h = 4099, 1024
        w = mx.full((v, h), -1.0, mx.bfloat16)
        w[5, 0] = -0.5
        w[-1, 0] = -0.5
        head = mi.GreedyHead(w, implementation="screen")
        x = mx.zeros((h,), mx.bfloat16)
        self.assertEqual(head._candidates(x)[0].item(), v)
        self.assertEqual(head(x).item(), 0)
        x[0] = 1
        self.assertEqual(head(x).item(), 5)
        self.check_ids(head, w, x)
        x[1] = 1024
        self.check_ids(head, w, x)
        self.assertEqual(head(x).item(), 0)

    def test_extreme_values_and_noncontiguous_input(self):
        mx.random.seed(187)
        w = mx.random.normal((4100, 1024)).astype(mx.bfloat16)
        x = mx.random.normal((2048,)).astype(mx.bfloat16)[::2]
        head = mi.GreedyHead(w, implementation="screen")
        self.check_ids(head, w, x)
        for power in (-120, -64, -8, 16, 32, 70):
            scaled = (x.astype(mx.float32) * 2.0**power).astype(mx.bfloat16)
            self.check_ids(head, w, scaled)
        for value in (float("inf"), float("-inf"), float("nan")):
            row = mx.zeros((1024,), mx.bfloat16)
            row[0] = value
            self.check_ids(head, w, row)
        with self.assertRaises(ValueError):
            mi.GreedyHead(w * mx.array(float("inf"), mx.bfloat16), implementation="screen")

    def test_preparation_freezes_the_same_weights_for_both_passes(self):
        mx.random.seed(713)
        w = mx.random.normal((4111, 1024)).astype(mx.bfloat16)
        x = w[-1]
        expected = mx.argmax(x @ w.T).item()
        head = mi.GreedyHead(w, implementation="screen")
        w[:] = 0
        self.assertNotEqual(expected, 0)
        self.assertEqual(head(x).item(), expected)
