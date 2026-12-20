"""Regression checks for filtered sampling, route planning and RMS reductions."""
import math
import unittest

import mlx.core as mx
import metalinfer as mi


class TestDecode(unittest.TestCase):
    def test_device_sampling(self):
        mx.random.seed(120)
        seed = 0xCAFE_F00D_0123_4567
        pos = 0xFFFF_FFFE
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            logits = mx.random.normal((1031, 4)).T.astype(dtype)
            for k, p in [(None, 1.0), (1, 0.5), (40, 0.95), (None, 0.9), (1500, 1.0)]:
                args = (logits, seed, pos, 0.7, k, p)
                ids = mi.sample_topkp_gpu(*args)
                self.assertEqual((ids.dtype, ids.shape), (mx.int32, (4,)))
                self.assertEqual(ids.tolist(), mi.sample_topkp(*args))
                self.assertEqual(ids.tolist(), mi.sample_topkp_gpu(*args).tolist())

    def test_device_sampling_order_and_invalid_rows(self):
        # Uniform mass and a power-of-two vocabulary put p exactly on a
        # SIMD boundary. The full-row denominator keeps 32, not 16, tokens.
        logits = mx.zeros((12, 128))
        ids = mi.sample_topkp_gpu(logits, 42, top_k=64, top_p=0.25)
        expected = [max(range(32), key=lambda i: mi.gumbel_noise_f32(42, r, i))
                    for r in range(12)]
        self.assertEqual(ids.tolist(), expected)
        for k in (None, 1, 2, 40):
            row = mx.array([math.nan, math.inf, -math.inf, -3.])
            token = mi.sample_topkp_gpu(row, 7, top_k=k, top_p=0.99)
            self.assertEqual(token.shape, ())
            self.assertEqual(token.item(), 3)
            self.assertEqual(mi.sample_topkp_gpu(row[:3], 7, top_k=k, top_p=0.9).item(), 0)
        for kwargs in ({"top_k": 0}, {"top_p": 0}, {"temperature": math.nan}):
            with self.assertRaises(ValueError):
                mi.sample_topkp_gpu(logits, 42, **kwargs)

    def test_block_topk_order(self):
        from metalinfer._sampling import _block_topk

        for n in (1023, 2048, 2049, 4096, 6147):
            rows = [[float((i * 7) % 13) for i in range(n)],
                    [-math.inf] * n, [0.] * n, [-math.inf] * (n - 1) + [4.]]
            # Force winners and ties across the last block boundary.
            rows[0][-1] = rows[0][0] = 13.
            for k in (2, 31, 32, 33, 40, min(n, 2048)):
                expected = [sorted(range(n), key=lambda i: -row[i])[:k] for row in rows]
                ids = _block_topk(mx.array(rows), k)
                self.assertEqual(ids.dtype, mx.uint32)
                self.assertEqual(ids.tolist(), expected, (n, k))

    def test_topk_auto_dispatch(self):
        from metalinfer import _sampling as sampling
        from unittest.mock import patch

        x = mx.random.normal((4, 16384))
        with patch("metalinfer.device.architecture", return_value="applegpu_g17d"), \
                patch.object(sampling, "_topk_candidates", wraps=sampling._topk_candidates) as select, \
                patch.object(sampling, "_block_topk", side_effect=AssertionError("unexpected sort")):
            args = (x, 42, 100, 0.7, 40, 0.95)
            self.assertEqual(mi.sample_topkp_gpu(*args).tolist(),
                             mi.sample_topkp_gpu(*args, selection="full").tolist())
            mi.sample_topkp_gpu(x, 42, top_k=41)
            mi.sample_topkp_gpu(x, 42, top_k=40, top_p=0.1)
            mi.sample_topkp_gpu(x[0], 42, top_k=40)
            mi.sample_topkp_gpu(x.astype(mx.float16), 42, top_k=40)
            select.assert_called_once()
        with patch("metalinfer.device.architecture", return_value="applegpu_g17d"), \
                patch.object(sampling, "_block_topk", side_effect=AssertionError("unexpected sort")):
            self.assertEqual(sampling._topk_selection(4, 16384, 40, 1., mx.float32), "fused")
            self.assertEqual(sampling._topk_selection(4, 16384, 40, .95, mx.float32), "fused")
            expected = "parallel" if mx.__version__ == "0.32.5" else "fused"
            for r in (1, 4):
                self.assertEqual(sampling._topk_selection(r, 131072, 40, .95, mx.float32), expected)
            for vocab in (130560, 151936, 201024, 248100, 248320):
                mode = "full" if vocab in (130560, 248100) and expected != "parallel" else expected
                self.assertEqual(sampling._topk_selection(1, vocab, 20, .95, mx.float32), mode)
                self.assertEqual(sampling._topk_selection(1, vocab, 20, 1., mx.float32),
                                 "fused" if mx.__version__ == "0.32.5" else "full")
                # Rounding to BF16 before widening creates many ties across blocks.
                logits = mx.random.normal((vocab,)).astype(mx.bfloat16).astype(mx.float32)
                args = (logits, 9, 71, .6, 20, .95)
                self.assertEqual(mi.sample_topkp_gpu(*args).item(),
                                 mi.sample_topkp_gpu(*args, selection="full").item())
        with patch("metalinfer.device.architecture", return_value="unknown"), \
                patch.object(sampling, "_topk_candidates") as select:
            mi.sample_topkp_gpu(*args)
            select.assert_not_called()

    def test_m4_auto_matches_full_for_live_inputs(self):
        from unittest.mock import patch
        from metalinfer import device, _sampling as sampling

        mx.random.seed(142)
        with patch.object(device, "architecture", return_value=device.G16G), \
                patch.object(device, "device_name", return_value="Apple M4"), \
                patch.object(mx, "__version__", device.MLX_VERSION), \
                patch.object(sampling, "_topk_candidates", wraps=sampling._topk_candidates) as candidates:
            for vocab in device._M4_TOPK_VOCABS:
                x = mx.random.normal((vocab,)).astype(mx.bfloat16).astype(mx.float32)
                peaked = x.at[:4].add(mx.array([24., 23., 22., 21.]))
                for k, p in device._M4_TOPK_MODES:
                    for logits, seed, pos, temp in ((x, 42, 100, 0.7), (peaked[None], 37, 111, 1.0)):
                        args = (logits, seed, pos, temp, k, p)
                        expected = mi.sample_topkp_gpu(*args, selection="full")
                        candidates.reset_mock()
                        actual = mi.sample_topkp_gpu(*args)
                        self.assertEqual(candidates.call_count, 1)
                        self.assertTrue(mx.array_equal(actual, expected).item(), (vocab, k, p, seed))

    def test_bounded_dispatch_scope(self):
        from unittest.mock import patch
        from metalinfer import _sampling as sampling

        with patch("metalinfer.device.architecture", return_value="applegpu_g17d"), \
                patch.object(mx, "__version__", "0.32.5"):
            for vocab in (130560, 151936, 201024, 248100, 248320):
                for k in (20, 40, 50, 64):
                    for p, path in ((0.9, "parallel"), (0.95, "parallel"), (1.0, "fused")):
                        self.assertEqual(sampling._topk_selection(1, vocab, k, p, mx.float32), path)
            for args in ((1, 248320, 32, 1., mx.float32), (2, 248320, 40, 0.95, mx.float32),
                         (1, 248320, 40, 0.8, mx.float32), (1, 248321, 64, 1., mx.float32),
                         (1, 151936, 64, .9, mx.float16)):
                self.assertEqual(sampling._topk_selection(*args), "full")
            with patch.object(mx, "__version__", "unqualified"):
                self.assertEqual(sampling._topk_selection(1, 248320, 64, .95, mx.float32), "full")

    def test_block_sampling(self):
        mx.random.seed(123)
        x = mx.random.normal((6147, 4))
        x[2047:2050, :] = mx.array([math.nan, math.inf, -math.inf])[:, None]
        x[:, 0] = math.nan
        x[:, 1] = 0.
        x[-1, 2] = 20.
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            logits = x.astype(dtype).T
            for k, p in ((1, 0.9), (40, 1.), (33, 0.001), (65, 0.95), (None, 0.95)):
                args = (logits, 0xFF00_FFFF_0000_1234, 0xFFFF_FFFE, 0.8, k, p)
                full = mi.sample_topkp_gpu(*args, selection="full")
                blocked = mi.sample_topkp_gpu(*args, selection="blocked")
                self.assertEqual(blocked.tolist(), full.tolist(), (dtype, k, p))
                fused = mi.sample_topkp_gpu(*args, selection="fused")
                self.assertEqual(fused.tolist(), full.tolist(), (dtype, k, p))
                parallel = mi.sample_topkp_gpu(*args, selection="parallel")
                self.assertEqual(parallel.tolist(), full.tolist(), (dtype, k, p))
                self.assertEqual(blocked[0].item(), 0)
        self.assertEqual(mi.sample_topkp_gpu(x[:, 2], 42, top_k=40, top_p=0.01,
                                            selection="blocked").item(), 6146)
        with self.assertRaisesRegex(ValueError, "selection"):
            mi.sample_topkp_gpu(x[:, 0], 42, selection="unknown")

    def test_fused_topk_fallback(self):
        from metalinfer import _sampling as sampling

        for n, k in ((2048, 40), (262145, 64), (8192, 65)):
            x = mx.random.normal((n,))
            args = (x, 23, 9, 0.5, k, 0.95)
            self.assertFalse(sampling._can_merge_topk(n, k))
            self.assertEqual(mi.sample_topkp_gpu(*args, selection="fused").item(),
                             mi.sample_topkp_gpu(*args, selection="full").item())

    def test_fused_topk_prefix_and_cutoff(self):
        from metalinfer._sampling import _merged_topk

        mx.random.seed(14)
        for n, k in ((2051, 2), (6147, 33), (16384, 40), (131072, 64), (248100, 40), (248320, 50), (262144, 64)):
            x = mx.random.normal((5, n))
            x[0] = mx.round(x[0] * 2)
            x[1] = 0.
            x[2] = -math.inf
            x[3, 1:] = math.nan
            x[3, -1] = math.inf
            x[4, -1] = 20.
            ref = mx.argsort(mx.where(mx.isfinite(x), -x, mx.inf))[:, :k]
            self.assertTrue(mx.array_equal(_merged_topk(x, k), ref).item())
            for p in (0.0001, 32 / n, 0.95, 1.0):
                args = (x, 0x123456789ABCDEF0, 0xFFFFFFFE, 0.7, k, p)
                expected = mi.sample_topkp_gpu(*args, selection="full").tolist()
                for mode in ("fused", "parallel"):
                    self.assertEqual(mi.sample_topkp_gpu(*args, selection=mode).tolist(), expected)

    def test_parallel_mass_cutoff(self):
        from metalinfer._sampling import _topkp_stats

        # Many small contributions after a unit weight round differently
        # when reduced in parallel. Check both sides of the reference cutoff.
        n = 248320
        logits = mx.full((1, n), -17.5)
        logits[0, 0] = logits[0, 256] = 0.0
        total = _topkp_stats(logits, mx.array([1.0, 0.95]))[1].item()
        rows = mx.broadcast_to(logits, (16, n))
        selections = []
        for delta in (-1e-7, 0., 1e-7):
            args = (rows, 1023, 7, 1., 20, (1 + delta) / total)
            ref = mi.sample_topkp_gpu(*args, selection="fused").tolist()
            self.assertEqual(mi.sample_topkp_gpu(*args, selection="parallel").tolist(), ref)
            selections.append(set(ref))
        self.assertEqual(selections[0], {0})
        self.assertEqual(selections[-1], {0, 256})

    def test_slot_plan_partial_and_multiple_simd_groups(self):
        pad = 0xFFFFFFFF
        for experts in (1, 7, 31, 32, 33, 63, 64, 95, 97, 128, 129, 384, 513, 1024):
            route = [(i * 17) % experts for i in range(67)] + [experts - 1] * 9
            plan, cap = mi.moe_slot_plan_m4(mx.array(route), experts)
            expected = []
            for expert in range(experts):
                hits = [i for i, e in enumerate(route) if e == expert]
                for start in range(0, len(hits), 4):
                    expected.append([expert] + (hits[start:start + 4] + [pad] * 4)[:4])
            expected.extend([[pad] * 5] * (cap - len(expected)))
            self.assertEqual(plan.tolist(), expected, experts)

        with self.assertRaisesRegex(ValueError, "slot_cap"):
            mi.moe_slot_plan_m4(mx.arange(9), 9, slot_cap=2)

    def test_moe_shared_plan_matches_two_gathers(self):
        mx.random.seed(122)
        rows, experts, top_k, d, hidden = 6, 4, 2, 512, 96
        x = (0.1 * mx.random.normal((rows, d))).astype(mx.bfloat16)
        idx = mx.array([[0, 1], [0, 3], [0, 1], [0, 2], [0, 2], [0, 1]], mx.uint32)
        for bits, group, mode in [(4, 16, "nvfp4"), (4, 32, "mxfp4"), (8, 32, "mxfp8")]:
            fmt = dict(group_size=group, bits=bits, mode=mode)
            def quant(shape):
                return mx.quantize((0.1 * mx.random.normal(shape)).astype(mx.bfloat16), **fmt)
            gate, gs = quant((experts, 2 * hidden, d))
            down, ds = quant((experts, d, hidden))
            got = mi.moe_m4_swiglu_down(x, gate, gs, down, ds, idx, bits=bits, group_size=group)
            raw = mx.gather_qmm(x[:, None, None, :], gate, gs, rhs_indices=idx, **fmt)
            g, u = raw[..., ::2].astype(mx.float32), raw[..., 1::2].astype(mx.float32)
            act = (mx.tanh(g / 10) * 10 * mx.sigmoid(g) * mx.tanh(u / 10) * 10).astype(x.dtype)
            ref = mx.gather_qmm(act, down, ds, rhs_indices=idx, **fmt)
            self.assertEqual(got.shape, (rows, top_k, 1, d))
            self.assertLess(mx.max(mx.abs(got - ref)).item(), 0.01, mode)
        with self.assertRaises(ValueError):
            mi.moe_m4_swiglu_down(x, gate, gs, down, ds[:, :, :1], idx)

    def test_rms_shapes_and_specializations(self):
        mx.random.seed(123)
        for d in (1, 97, 128, 129, 2048, 4095, 4096):
            h, a = mx.random.normal((2, 3, d))
            for boundary in (True, False):
                r, n = mi.prefill_residual_rms(h, a, boundary=boundary)
                ref = a if boundary else h + a
                self.assertTrue(mx.array_equal(r, ref).item())
                self.assertLess(mx.max(mx.abs(n - mx.fast.rms_norm(ref, None, 1e-6))).item(), 1e-5)
        w = mx.ones((2048,), mx.bfloat16)
        for shape, eps in [((2048,), 1e-5), ((1, 2048), 0.1), ((1, 1, 2048), 1e-5)]:
            x = mx.full(shape, 0.01, mx.bfloat16)
            r, n = mi.packed_residual_rmsnorm(x, x, w, eps, auto_fallback=False)
            self.assertEqual((r.shape, n.shape), (shape, shape))
            self.assertTrue(mx.array_equal(n, mx.fast.rms_norm(x + x, w, eps)).item())

class TestTuning(unittest.TestCase):
    def test_require_win_rate_and_median_gap(self):
        from metalinfer._measurement import recommend

        for candidates, expected in (([8] * 40, "candidate"), ([12] * 40, "baseline"),
                                     ([9.9] * 40, "inconclusive"),
                                     ([8] * 29 + [11] * 11, "inconclusive")):
            self.assertEqual(recommend({"candidate_us": candidates, "baseline_us": [10] * 40}), expected)

    def test_custom_topk_case(self):
        from metalinfer import tune

        case = tune._single_case("merge", ["1", "131072", "64", "0.9"])
        self.assertEqual(case.keywords, dict(rows=1, vocab=131072, k=64, p=0.9, group="merge"))
        wide = tune._single_case("adaptive", ["1", "262144", "64", "0.95"])
        self.assertEqual(wide.keywords, dict(rows=1, vocab=262144, k=64, p=0.95, group="adaptive"))
        for group, args in [("merge", "1 262145 64 0.9"), ("merge", "1 4096 65 0.7"),
                            ("mass", "1 248320 20 1.0"), ("mass", "1 262145 20 0.95"),
                            ("adaptive", "1 262145 40 0.95"), ("adaptive", "1 2049 65 1"),
                            ("topk", "4 2048 40 1"), ("topk", "4 16384 1 1"),
                            ("topk", "4 16384 40 nan"), ("moe", "1 131072 40 1")]:
            with self.assertRaises(ValueError):
                tune._single_case(group, args.split())

    def test_active_benchmark_blocks_tuning(self):
        from unittest.mock import patch
        from metalinfer import _measurement as m

        with patch.object(m.subprocess, "check_output", return_value="  123 devlocal/apxel/runs/test/paced"):
            with self.assertRaisesRegex(RuntimeError, "active workload"):
                m.check_idle()

    def test_nucleus_cases(self):
        from metalinfer import tune

        args = "1 248320 f32 0.95 0.7 peaked".split()
        self.assertEqual(tune._single_case("nucleus", args).keywords,
                         dict(rows=1, vocab=248320, dtype="f32", p=0.95, temperature=0.7, pattern="peaked"))
        for i, bad in [(0, "0"), (1, "262145"), (2, "u32"), (3, "1"), (4, "nan"),
                       (4, "0"), (5, "unknown")]:
            with self.assertRaises(ValueError):
                tune._single_case("nucleus", args[:i] + [bad] + args[i+1:])
        with self.assertRaises(ValueError):
            tune._single_case("nucleus", args[:-1])

    def test_custom_paged_cases(self):
        from metalinfer import tune

        args = (1, 8, 2, 256, 8192, 32)
        for group in ("paged", "paged-mlx"):
            case = tune._single_case(group, list(map(str, args)))
            self.assertEqual(case.keywords, {"case": args, "single": group == "paged"})
        for bad in ("1 8 2 128", "1 8 3 128 128 2", "1 8 2 80 128 2",
                    "1 8 2 128 127 4", "1 8 2 128 128 1", "1 8 2 128 128 257"):
            with self.assertRaises(ValueError):
                tune._single_case("paged", bad.split())

    def test_discard_entire_unstable_series(self):
        from metalinfer import _measurement as m

        for times in ([10] * 39 + [19], [10] * 32 + [12] * 8):
            for a, b in ((times, [10] * 40), ([10] * 40, times)):
                with self.assertRaisesRegex(RuntimeError, "discarding all pairs"):
                    m.check_samples({"blocks": 40, "candidate_us": a, "baseline_us": b})

    def test_busy_device_does_not_produce_profile(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from metalinfer import tune, _measurement as m

        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "profiles"
            with patch.object(m, "exclusive_lock"), patch("builtins.print"), \
                 patch.object(tune, "_sampling") as sample, \
                 patch.object(m.time, "monotonic", side_effect=[0.0, 16.0]), \
                 patch.object(m.subprocess, "check_output", side_effect=["", '"Device Utilization %"=89']):
                self.assertEqual(tune.run("sampling", "test.lock", str(dest)), 1)
            sample.assert_not_called()
            self.assertFalse(dest.exists())
