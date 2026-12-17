"""End-to-end parity tests for MetalInfer Python MLX wrappers."""

from __future__ import annotations

import math
import unittest

import mlx.core as mx
import metalinfer as mi
from metalinfer import loopmix, short_conv


class TestMetalInferOps(unittest.TestCase):
    def test_banded_prefill_sinks_and_padding(self) -> None:
        mx.random.seed(91)
        length, context, width = 33, 49, 128
        queries = mx.random.normal((2, length, 4, width)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        keys = mx.random.normal((2, 2, context, width)).astype(mx.bfloat16)
        values = mx.random.normal(keys.shape).astype(mx.bfloat16)
        relation = mx.random.normal((2, length, 4, 16)).astype(mx.bfloat16)
        sinks = mx.random.normal((2, length, 4))
        padding = mx.array([0, 4])
        output = mi.flash_banded_attention(queries, keys, values, relation, sinks, scale=width ** -0.5,
                                           window=16, left_padding=padding)
        distance = mx.arange(context - length, context)[:, None] - mx.arange(context)
        valid = (distance >= 0) & (distance < 16) & (mx.arange(context) >= padding[:, None, None])
        scores = (queries.astype(mx.float32) @ mx.repeat(keys, 2, axis=1).astype(mx.float32).swapaxes(-1, -2)) * width ** -0.5
        bias = mx.take_along_axis(relation, mx.clip(distance, 0, 15)[None, :, None, :], axis=-1)
        scores = mx.where(valid[:, None], scores + bias.transpose(0, 2, 1, 3), -mx.inf)
        scores = mx.concatenate([scores, sinks.transpose(0, 2, 1)[..., None]], axis=-1)
        reference = mx.softmax(scores, axis=-1)[..., :-1] @ mx.repeat(values, 2, axis=1).astype(mx.float32)
        self.assertEqual(output.shape, queries.shape)
        self.assertLess(mx.max(mx.abs(output.astype(mx.float32) - reference)).item(), 0.02)

    def test_route_topk_bias_excluded_from_weights(self) -> None:
        for experts in (31, 64):
            scores = mx.arange(experts, dtype=mx.float32)[None] / experts
            bias = (mx.arange(experts) == 0).astype(mx.float32)
            indices, weights = mi.route_topk(scores, bias, 2, 1.5)
            self.assertEqual(sorted(indices[0].tolist()), [0, experts - 1])
            selected = mx.take_along_axis(mx.sigmoid(scores), indices, axis=-1)
            self.assertTrue(mx.allclose(weights, selected / selected.sum() * 1.5).item())
        with self.assertRaises(ValueError):
            mi.route_topk(scores, bias, experts + 1, 1.0)

    def test_wide_gemv_and_rms_casts(self) -> None:
        mx.random.seed(92)
        weights = mx.random.normal((67, 2304)).astype(mx.bfloat16)
        inputs = mx.random.normal((3, 2304)).astype(mx.bfloat16)
        actual = mi.wide_gemv(weights, inputs)
        reference = inputs.astype(mx.float32) @ weights.astype(mx.float32).T
        self.assertTrue(mx.allclose(actual.astype(mx.float32), reference, atol=0.002, rtol=0.005).item())
        for width in (127, 2304, 4100):
            values = mx.random.normal((3, width)).astype(mx.bfloat16)
            scale = mx.random.normal((width,))
            result = mi.rms_norm_fused(values, scale, 1e-6, mx.bfloat16, mx.float32)
            expected = mx.fast.rms_norm(values.astype(mx.float32), scale, 1e-6).astype(mx.bfloat16)
            self.assertTrue(mx.array_equal(result, expected).item())

    def test_short_conv_state_handoff(self) -> None:
        mx.random.seed(787)
        inputs = mx.random.normal((1, 26, 264)).astype(mx.bfloat16)[..., :256]
        history = mx.random.normal((1, 3, 256))
        for dynamic in (False, True):
            weights = mx.random.normal((4, 256) if dynamic else (256, 4)).astype(mx.bfloat16)
            taps = mx.random.normal((1, 26, 12))[..., :8] if dynamic else None

            def options(start, stop):
                return {} if taps is None else {'dynamic': taps[:, start:stop], 'heads': 2}

            expected, final = short_conv.prefill(inputs, weights, history, 0.5, **options(0, 26))
            prefix, state = short_conv.prefill(inputs[:, :17], weights, history, 0.5, **options(0, 17))
            self.assertTrue(mx.array_equal(prefix, expected[:, :17]).item())
            self.assertTrue(mx.array_equal(state, inputs[:, 14:17].astype(mx.float32)).item())
            for start, length, accepted in ((17, 8, 2), (19, 6, 0), (19, 1, 1), (20, 6, 6)):
                stop = start + length
                rows = tuple(state[:, index:index + 1] for index in range(3))
                output, window = short_conv.decode(inputs[:, start:stop], weights, rows, 0.5, **options(start, stop))
                self.assertTrue(mx.array_equal(output, expected[:, start:stop]).item())
                self.assertTrue(mx.array_equal(window, inputs[:, start - 3:stop].astype(mx.float32)).item())
                state = window[:, accepted:accepted + 3]
            self.assertTrue(mx.array_equal(state, final).item())

    def test_loopmix_packed_and_paired(self) -> None:
        mx.random.seed(914)
        inputs = mx.random.normal((6, 3, 384))
        weights = mx.random.normal((6, 384, 64)).astype(mx.bfloat16)
        packed = loopmix.pack_weight(weights)
        projected = loopmix.project(inputs, weights).reshape(3, 2, 3, 64)
        expected = projected.sum(axis=1).astype(mx.bfloat16).astype(mx.float32)
        for layout in (None, packed):
            actual = loopmix.project(inputs, weights, paired=True, packed=layout)
            self.assertTrue(mx.array_equal(actual, expected).item())
        with self.assertRaises(ValueError):
            loopmix.project(inputs, weights, paired=True, packed=packed[:, :1])

    def test_device_info(self) -> None:
        info = mi.device_info()
        self.assertIsInstance(info, dict)
        self.assertTrue(len(mi.architecture()) > 0)

    def test_packed_residual_rmsnorm_parity(self) -> None:
        mx.random.seed(1)
        x = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16)
        delta = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16) * 0.2
        w = mx.random.normal((2048,), dtype=mx.bfloat16) * 0.1 + 1.0

        res, norm = mi.packed_residual_rmsnorm(x, delta, w, eps=1e-5)
        ref_res = x + delta
        ref_norm = mx.fast.rms_norm(ref_res, w, 1e-5)
        mx.eval(res, norm, ref_res, ref_norm)

        self.assertTrue(bool(mx.array_equal(res, ref_res).item()))
        max_err = float(mx.max(mx.abs(norm.astype(mx.float32) - ref_norm.astype(mx.float32))).item())
        self.assertLessEqual(max_err, 2e-2)

        # Fallback path for non-2048 shape
        x_small = mx.random.normal((2, 128), dtype=mx.bfloat16)
        d_small = mx.random.normal((2, 128), dtype=mx.bfloat16)
        w_small = mx.ones((128,), dtype=mx.bfloat16)
        r2, n2 = mi.packed_residual_rmsnorm(x_small, d_small, w_small, eps=1e-5)
        mx.eval(r2, n2)
        self.assertEqual(r2.shape, (2, 128))
        self.assertEqual(n2.shape, (2, 128))

    def test_multirow_gemv_and_qkv3_parity(self) -> None:
        mx.random.seed(2)
        rows, k = 4, 256
        w = mx.random.normal((256, k), dtype=mx.bfloat16) * 0.1
        x = mx.random.normal((rows, k), dtype=mx.bfloat16) * 0.1
        y = mi.multirow_gemv(w, x)
        ref = x @ w.T
        mx.eval(y, ref)
        err = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLessEqual(err, 2e-2)

        x3 = mx.random.normal((3, rows, k), dtype=mx.bfloat16) * 0.1
        c0, c1, c2 = 128, 192, 256
        y3 = mi.multirow_gemv_qkv3(w, x3, c0, c1, c2)
        ref3 = mx.concatenate(
            [x3[0] @ w[:c0].T, x3[1] @ w[c0:c1].T, x3[2] @ w[c1:c2].T], axis=-1
        )
        mx.eval(y3, ref3)
        err3 = float(mx.max(mx.abs(y3.astype(mx.float32) - ref3.astype(mx.float32))).item())
        self.assertLessEqual(err3, 2e-2)

    def test_moe_slot_m4_qmv_matches_gather_qmm_nvfp4(self) -> None:
        mx.random.seed(3)
        experts, out_dim, k = 16, 128, 512
        rows, top_k = 6, 4
        w_fp = mx.random.normal((experts, out_dim, k), dtype=mx.bfloat16) * 0.2
        wq, sc = mx.quantize(w_fp, group_size=16, bits=4, mode="nvfp4")
        x = mx.random.normal((rows, k), dtype=mx.bfloat16) * 0.2
        # Deliberately create high expert sharing across rows (2..6 hits per expert).
        idx = mx.array(
            [
                [0, 1, 2, 3],
                [0, 1, 4, 5],
                [0, 1, 2, 6],
                [0, 1, 2, 7],
                [0, 2, 4, 8],
                [1, 2, 4, 9],
            ],
            dtype=mx.uint32,
        )
        y = mi.moe_slot_m4_qmv(x, wq, sc, idx, experts, top_k, bits=4, group_size=16)
        ref = mx.gather_qmm(
            x.reshape(rows, 1, 1, k),
            wq,
            sc,
            rhs_indices=idx,
            transpose=True,
            group_size=16,
            bits=4,
            mode="nvfp4",
        )
        mx.eval(y, ref)
        self.assertEqual(y.shape, ref.shape)
        max_err = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLessEqual(max_err, 5e-2)

    def test_moe_slot_m4_qmv_swiglu(self) -> None:
        mx.random.seed(4)
        experts, out_dim, k = 8, 128, 512
        rows, top_k = 4, 2
        w_fp = mx.random.normal((experts, out_dim, k), dtype=mx.bfloat16) * 0.2
        wq, sc = mx.quantize(w_fp, group_size=16, bits=4, mode="nvfp4")
        x = mx.random.normal((rows, k), dtype=mx.bfloat16) * 0.2
        idx = mx.array([[0, 1], [0, 2], [0, 1], [1, 3]], dtype=mx.uint32)

        act = mi.moe_slot_m4_qmv_swiglu(
            x, wq, sc, idx, experts, top_k, bits=4, group_size=16, gate_cap=10.0, up_cap=10.0
        )
        raw = mi.moe_slot_m4_qmv(x, wq, sc, idx, experts, top_k, bits=4, group_size=16).reshape(
            rows * top_k, out_dim // 2, 2
        )
        g = raw[..., 0].astype(mx.float32)
        u = raw[..., 1].astype(mx.float32)
        ref = (mx.tanh(g / 10.0) * 10.0 * mx.sigmoid(g) * mx.tanh(u / 10.0) * 10.0).astype(mx.bfloat16)
        mx.eval(act, ref)
        max_err = float(mx.max(mx.abs(act.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLessEqual(max_err, 3e-2)

    def test_xattn_verify_parity(self) -> None:
        mx.random.seed(5)
        hkv, gqa, rows, base, d, rel_w, window = 2, 2, 4, 48, 128, 8, 32
        hq = hkv * gqa
        seq = base + rows
        scale = 1.0 / math.sqrt(d)

        q = mx.random.normal((1, hq, rows, d), dtype=mx.bfloat16) * 0.1
        k = mx.random.normal((1, hkv, seq, d), dtype=mx.bfloat16) * 0.1
        v = mx.random.normal((1, hkv, seq, d), dtype=mx.bfloat16) * 0.1
        rel = mx.random.normal((1, rows, hq, rel_w), dtype=mx.bfloat16) * 0.05
        sinks = mx.random.normal((1, rows, hq), dtype=mx.bfloat16) * 0.2

        out = mi.xattn_verify(q, k, v, rel, sinks, scale, base, window=window, blocks=32)
        mx.eval(out)
        self.assertEqual(out.shape, (1, hq, rows, d))

        # Reference on row 0, head 0
        q0 = q[0, 0, 0].astype(mx.float32)
        lo = max(0, base + 1 - window)
        k0 = k[0, 0, lo : base + 1].astype(mx.float32)
        v0 = v[0, 0, lo : base + 1].astype(mx.float32)
        scores = (k0 @ (q0 * scale))
        n = base + 1 - lo
        bias = mx.zeros((n,), dtype=mx.float32)
        r_slice = rel[0, 0, 0, : min(rel_w, n)].astype(mx.float32)[::-1]
        bias = mx.concatenate([mx.zeros((n - int(r_slice.size),), dtype=mx.float32), r_slice])
        scores = scores + bias
        s0 = sinks[0, 0, 0].astype(mx.float32).reshape(1)
        all_scores = mx.concatenate([s0, scores])
        probs = mx.softmax(all_scores)[1:]
        ref0 = (probs[:, None] * v0).sum(axis=0)
        mx.eval(ref0)
        err = float(mx.max(mx.abs(out[0, 0, 0].astype(mx.float32) - ref0)).item())
        self.assertLessEqual(err, 2e-2)

    def test_sample_gumbel_and_topkp_and_accept_len(self) -> None:
        mx.random.seed(6)
        rows, vocab = 4, 4096
        seed, base_pos, temp = 0xCAFEBABE12345678, 11, 0.7
        logits = mx.random.normal((rows, vocab), dtype=mx.float32) * 2.0
        toks_gpu = mi.sample_gumbel(logits, seed=seed, base_pos=base_pos, temperature=temp)
        mx.eval(toks_gpu)
        got = toks_gpu.tolist()

        # Verify bit-exact agreement with Python host SplitMix64 reference.
        host_logits = logits.tolist()
        inv_t = 1.0 / temp
        for r in range(rows):
            best_sc = float("-inf")
            best_tok = 0
            for i, z in enumerate(host_logits[r]):
                sc = z * inv_t + mi.gumbel_noise_f32(seed, base_pos + r, i)
                if sc > best_sc:
                    best_sc = sc
                    best_tok = i
            self.assertEqual(got[r], best_tok)

        # Verify top_k + top_p sparse path produces valid high-probability tokens
        # and is deterministic across repeated calls.
        t1 = mi.sample_topkp(logits, seed=seed, base_pos=base_pos, temperature=temp, top_k=40, top_p=0.95)
        t2 = mi.sample_topkp(logits, seed=seed, base_pos=base_pos, temperature=temp, top_k=40, top_p=0.95)
        self.assertEqual(t1, t2)
        self.assertEqual(len(t1), rows)

        # Verify accept_len
        a = mi.accept_len(mx.array([1, 2, 3, 9, 5], dtype=mx.int32), mx.array([1, 2, 3, 4, 5], dtype=mx.int32))
        mx.eval(a)
        self.assertEqual(int(a.item()), 3)


    def test_topkp_sparse_dense_and_small_vocab(self):
        self.assertEqual(mi.sample_topkp(mx.array([0., 3., 1.]), 10, top_k=1), [1])
        self.assertEqual(mi.sample_topkp(mx.array([-mx.inf, -mx.inf]), 10, top_p=0.9), [0])
        # Equal scores straddle the top-k boundary. Lower token IDs win ties.
        rows = [[1., 2., 3.] + [-100.] * 1021, [0.] * 1024, [0.] + [-14.1] * 1023]
        logits = mx.array(rows).T
        mx.eval(logits)
        for k, p in ((7, 0.9), (None, 0.9999), (1, 1.0), (7, 1.0)):
            expected = []
            for r, row in enumerate(rows):
                ids = sorted(range(len(row)), key=lambda i: -row[i])
                total = math.fsum(math.exp(v) for v in row)
                eligible = []
                mass = 0.0
                for i in ids[:k]:
                    eligible.append(i)
                    mass += math.exp(row[i])
                    if mass >= p * total:
                        break
                expected.append(max(eligible, key=lambda i: row[i] + mi.gumbel_noise_f32(42, 11 + r, i)))
            self.assertEqual(mi.sample_topkp(logits.T, seed=42, base_pos=11, top_k=k, top_p=p), expected)

    def test_low_precision_inputs_match_explicit_promotion(self):
        mx.random.seed(312)
        x = mx.random.normal((1, 9, 64)).astype(mx.bfloat16)
        for dtype in (mx.float16, mx.bfloat16):
            w = mx.random.normal((64, 3)).astype(dtype)
            logits = mx.random.normal((3, 4097)).astype(dtype)
            self.assertTrue(mx.array_equal(
                mi.causal_depthwise_conv(x, w), mi.causal_depthwise_conv(x, w.astype(mx.float32))
            ).item())
            self.assertTrue(mx.array_equal(
                mi.sample_gumbel(logits, 42), mi.sample_gumbel(logits.astype(mx.float32), 42)
            ).item())

    def test_invalid_sampling_and_cache_metadata(self):
        x = mx.ones((2, 3))
        for kwargs in ({"temperature": 0}, {"top_k": 0}, {"top_p": 1.2}):
            with self.assertRaises(ValueError):
                mi.sample_topkp(x, 42, **kwargs)
        q = mx.ones((1, 2, 32))
        cache = mx.ones((1, 16, 1, 32))
        with self.assertRaisesRegex(ValueError, "block_tables"):
            mi.paged_attention_decode(q, cache, cache, mx.array([0]), mx.array([1]))
        with self.assertRaisesRegex(ValueError, "context_lens"):
            mi.paged_attention_decode(q, cache, cache, mx.array([[0]]), mx.array([1, 2]))

    def test_causal_depthwise_conv_parity(self) -> None:
        mx.random.seed(101)
        length, channels, k = 32, 128, 4
        x = (mx.random.normal((1, length, channels)) * 0.25).astype(mx.bfloat16)
        w = (mx.random.normal((channels, k)) * 0.25).astype(mx.float32)
        got = mi.causal_depthwise_conv(x, w)
        x_pad = mx.pad(x.astype(mx.float32), [(0, 0), (k - 1, 0), (0, 0)])
        ref = mx.conv1d(x_pad, w.reshape(channels, k, 1), groups=channels).astype(mx.bfloat16)
        mx.eval(got, ref)
        diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLessEqual(diff, 1e-2)

    def test_gdn_fused_prep_parity(self) -> None:
        mx.random.seed(102)
        length, hk, hv, dk, dv, s = 24, 4, 4, 64, 64, 4
        c = 2 * hk * dk + hv * dv
        x = (mx.random.normal((1, length, c)) * 0.25).astype(mx.bfloat16)
        w = (mx.random.normal((c, s)) * 0.25).astype(mx.bfloat16)
        q, k, v = mi.gdn_fused_prep(
            x, w, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, eps=1e-6
        )
        # Reference in FP32
        x_pad = mx.pad(x.astype(mx.float32), [(0, 0), (s - 1, 0), (0, 0)])
        conv = mx.conv1d(x_pad, w.astype(mx.float32).reshape(c, s, 1), groups=c)
        act = conv * mx.sigmoid(conv)
        kd = hk * dk
        q_raw = act[:, :, :kd].reshape(1, length, hk, dk)
        k_raw = act[:, :, kd : 2 * kd].reshape(1, length, hk, dk)
        v_ref = act[:, :, 2 * kd :].reshape(1, length, hv, dv).astype(mx.bfloat16)
        q_ref = (q_raw * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * (dk ** -0.5)).astype(mx.bfloat16)
        k_ref = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(mx.bfloat16)
        mx.eval(q, k, v, q_ref, k_ref, v_ref)
        for name, a, b in [("q", q, q_ref), ("k", k, k_ref), ("v", v, v_ref)]:
            diff = float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())
            self.assertLessEqual(diff, 2e-2, f"{name} max_abs={diff}")

    def test_interleaved_qk_norm_rope_parity(self) -> None:
        mx.random.seed(103)
        b, l, h, d = 1, 32, 8, 128
        q = (mx.random.normal((b, l, h * d)) * 0.25).astype(mx.bfloat16)
        k = (mx.random.normal((b, l, h * d)) * 0.25).astype(mx.bfloat16)
        wq = (mx.random.normal((d,)) * 0.25 + 1.0).astype(mx.bfloat16)
        wk = (mx.random.normal((d,)) * 0.25 + 1.0).astype(mx.bfloat16)
        angles = mx.random.normal((l, d // 2)).astype(mx.float32)
        cos_t = mx.cos(angles)
        sin_t = mx.sin(angles)
        out_q, out_k = mi.interleaved_qk_norm_rope(q, k, wq, wk, cos_t, sin_t, num_heads=h, head_dim=d)
        # Stock MLX composed reference: RMSNorm + interleaved RoPE + transpose [B, L, H, D] -> [B, H, L, D]
        q4 = mx.fast.rms_norm(q.reshape(b, l, h, d), wq, 1e-6)
        k4 = mx.fast.rms_norm(k.reshape(b, l, h, d), wk, 1e-6)
        c_b = cos_t.reshape(1, l, 1, d // 2)
        s_b = sin_t.reshape(1, l, 1, d // 2)
        def _rot(t):
            tf = t.astype(mx.float32)
            a, bb = tf[..., 0::2], tf[..., 1::2]
            r0 = a * c_b - bb * s_b
            r1 = a * s_b + bb * c_b
            return mx.stack([r0, r1], axis=-1).reshape(b, l, h, d).transpose(0, 2, 1, 3).astype(t.dtype)
        ref_q, ref_k = _rot(q4), _rot(k4)
        mx.eval(out_q, out_k, ref_q, ref_k)
        dq = float(mx.max(mx.abs(out_q.astype(mx.float32) - ref_q.astype(mx.float32))).item())
        dk = float(mx.max(mx.abs(out_k.astype(mx.float32) - ref_k.astype(mx.float32))).item())
        self.assertLessEqual(dq, 2e-2)
        self.assertLessEqual(dk, 2e-2)

    def test_prefill_residual_rms_parity(self) -> None:
        mx.random.seed(104)
        rows, d = 64, 2048
        h = (mx.random.normal((rows, d)) * 0.25).astype(mx.float32)
        a = (mx.random.normal((rows, d)) * 0.25).astype(mx.float32)
        res, nrm = mi.prefill_residual_rms(h, a, eps=1e-6)
        ref_res = h + a
        ref_nrm = mx.fast.rms_norm(ref_res, None, 1e-6)
        mx.eval(res, nrm, ref_res, ref_nrm)
        self.assertLessEqual(float(mx.max(mx.abs(res - ref_res)).item()), 1e-6)
        self.assertLessEqual(float(mx.max(mx.abs(nrm - ref_nrm)).item()), 1e-5)

    def test_moe_swiglu_scaled_parity(self) -> None:
        mx.random.seed(105)
        pairs, i_dim, experts = 32, 768, 64
        y = (mx.random.normal((pairs, 2 * i_dim)) * 1.5).astype(mx.bfloat16)
        idx = mx.array([(p * 7) % experts for p in range(pairs)], dtype=mx.uint32)
        gs = (mx.random.uniform(0.5, 1.5, (experts,))).astype(mx.float32)
        got = mi.moe_swiglu_scaled(
            y, gate_cap=7.0, up_cap=7.0, expert_indices=idx, global_scales=gs, post_scale=0.5
        )
        sb = (gs[idx] * 0.5).astype(mx.bfloat16)[:, None]
        g = (y[:, 0::2] * sb).astype(mx.float32)
        u = (y[:, 1::2] * sb).astype(mx.float32)
        ref = (mx.tanh(g / 7.0) * 7.0 * mx.sigmoid(g) * mx.tanh(u / 7.0) * 7.0).astype(mx.bfloat16)
        mx.eval(got, ref)
        diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLessEqual(diff, 2e-2)

    def test_router16_and_prefill_outputs(self) -> None:
        mx.random.seed(54)
        weights = mx.random.normal((128, 2304)).astype(mx.bfloat16)
        inputs = mx.random.normal((3, 2304)).astype(mx.bfloat16)
        actual = mi.multirow_gemv_router16(weights, inputs)
        expected = mi.multirow_gemv(weights.astype(mx.float32), inputs, widen=True, auto_fallback=False)
        self.assertTrue(mx.array_equal(actual, expected).item())
        attention = mx.random.normal((2, 7, 3, 16)).transpose(0, 2, 1, 3)
        gate = mx.random.normal((2, 7, 96)).astype(mx.bfloat16)[..., ::2]
        output = mi.prefill_gate_out(attention, gate)
        reference = attention.transpose(0, 2, 1, 3).reshape(gate.shape) * mx.sigmoid(gate.astype(mx.float32))
        self.assertTrue(mx.array_equal(output, reference.astype(gate.dtype)).item())
        residual = mx.random.normal(gate.shape)
        result = mi.prefill_residual_out(residual, output, mx.bfloat16)
        self.assertTrue(mx.array_equal(result, (residual + output.astype(mx.float32)).astype(mx.bfloat16)).item())

    def test_moe_combine_layouts(self) -> None:
        weights = mx.array([[0.25, 0.75], [0.5, 0.5]])
        experts = mx.array([[1, 0], [0, 1]])
        scales = mx.array([0.5, 2.0])
        factor = mx.array([0.25])
        permutation = mx.argsort(experts.reshape(-1))
        inverse = mx.argsort(permutation)
        for width in (4, 2304):
            values = mx.arange(4 * width).reshape(2, 2, width).astype(mx.bfloat16)
            ordered = values.reshape(4, width)[permutation]
            for scaled in (False, True):
                gathered = scales[experts] * factor if scaled else None
                routing = weights * gathered if scaled else weights
                expected = mx.sum(values.astype(mx.float32) * routing[..., None], axis=1).astype(values.dtype)
                sorted_out = mi.moe_combine_sorted(ordered, inverse, weights, gathered)
                rows_out = mi.moe_combine_rows(values, weights, experts, scales if scaled else None,
                                               factor if scaled else None)
                self.assertTrue(mx.array_equal(sorted_out, expected).item())
                self.assertTrue(mx.array_equal(rows_out, expected).item())
        with self.assertRaises(ValueError):
            mi.moe_combine_rows(values, weights, experts, scales)

    def test_multirow_gemv_widen(self) -> None:
        mx.random.seed(410)
        weights = mx.random.normal((128, 2304))
        for dtype in (mx.bfloat16, mx.float16):
            rows = mx.random.normal((3, 2312))[:, :2304].astype(dtype)
            expected = mi.multirow_gemv(weights, rows.astype(mx.float32), auto_fallback=False)
            result = mi.multirow_gemv(weights, rows, widen=True, auto_fallback=False)
            self.assertEqual(result.dtype, mx.float32)
            self.assertTrue(mx.array_equal(result, expected).item())
        with self.assertRaisesRegex(ValueError, "R<=16"):
            mi.multirow_gemv(weights, mx.zeros((17, 2304)), widen=True, auto_fallback=False)

    def test_moe_swiglu_offset_prefill(self) -> None:
        mx.random.seed(339)
        for dtype in (mx.bfloat16, mx.float16):
            for width in (1152, 1153):
                for rows in (63, 64, 65):
                    with self.subTest(dtype=dtype, width=width, rows=rows):
                        values = mx.random.normal((rows * 2 * width + 1,)).astype(dtype)
                        view = values[1:].reshape(rows, 1, 2 * width)
                        indices = mx.arange(rows, dtype=mx.uint32) % 32
                        scales = mx.random.uniform(512, 4096, (32,))
                        for scaled in (False, True):
                            def activate(start, stop):
                                return mi.moe_swiglu_scaled(
                                    view[start:stop].reshape(-1, 2 * width),
                                    expert_indices=indices[start:stop] if scaled else None,
                                    global_scales=scales if scaled else None,
                                    post_scale=1 / 2688, gate_cap=4.0, up_cap=25.0,
                                )

                            expected = mx.concatenate([activate(0, 32), activate(32, rows)])
                            actual = mi.moe_swiglu_scaled(
                                view, expert_indices=indices if scaled else None,
                                global_scales=scales if scaled else None,
                                post_scale=1 / 2688, gate_cap=4.0, up_cap=25.0,
                            )
                            self.assertEqual(actual.shape, (rows, 1, width))
                            self.assertTrue(mx.array_equal(actual[:, 0], expected).item())

    def test_moe_swiglu_device_scales(self) -> None:
        values = mx.random.normal((8, 2304)).astype(mx.bfloat16)
        indices = mx.arange(8, dtype=mx.uint32)
        scales = mx.arange(1, 9, dtype=mx.float32)

        @mx.compile
        def run(factor):
            return mi.moe_swiglu_scaled(
                values, gate_cap=mx.array(4.0), up_cap=mx.array([25.0]),
                expert_indices=indices, global_scales=scales, post_scale=factor,
            )

        for factor in (0.25, 0.5):
            expected = mi.moe_swiglu_scaled(
                values, gate_cap=4.0, up_cap=25.0, expert_indices=indices,
                global_scales=scales, post_scale=factor,
            )
            self.assertTrue(mx.array_equal(run(mx.array(factor)), expected).item())
        with self.assertRaisesRegex(ValueError, "together"):
            mi.moe_swiglu_scaled(values, expert_indices=indices)
        with self.assertRaisesRegex(ValueError, "per row"):
            mi.moe_swiglu_scaled(values, expert_indices=indices[:-1], global_scales=scales)

    def test_l2_clip_fused_parity(self) -> None:
        mx.random.seed(106)
        b, l, h, d = 1, 64, 16, 128
        x = (mx.random.normal((b, l, h, d)) * 0.5).astype(mx.float32)
        scale = (mx.random.uniform(0.5, 1.5, (h, d))).astype(mx.float32)
        tau = (mx.random.uniform(0.8, 1.2, (l,))).astype(mx.float32)
        thr = 2.0
        got = mi.l2_clip_fused(x, scale, thr, tau=tau)
        xf = x * scale.reshape(1, 1, h, d)
        nrm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        m = mx.minimum(thr / (nrm + 1e-6), 1.0)
        ref = xf * m * tau.reshape(1, l, 1, 1)
        mx.eval(got, ref)
        self.assertLessEqual(float(mx.max(mx.abs(got - ref)).item()), 1e-5)

    def test_l2_clip_fused_views_and_device_threshold(self) -> None:
        clip = mx.compile(mi.l2_clip_fused)
        for width in (16, 128):
            for dtype in (mx.bfloat16, mx.float16):
                with self.subTest(width=width, dtype=dtype):
                    values = mx.ones((2, 3, 4, width + 8), dtype=dtype)[..., :width]
                    scale = (mx.arange(width * 4, dtype=mx.float32) / 64).reshape(width, 4).T
                    tau = mx.arange(1, 7, dtype=mx.float32)[::2]
                    for limit in (1.0, 512.0):
                        threshold = mx.array(limit)
                        got = clip(values, scale, threshold, tau)
                        scaled = values.astype(mx.float32) * scale
                        norm = mx.sqrt(mx.sum(scaled * scaled, axis=-1, keepdims=True))
                        clipped = (scaled * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(dtype)
                        expected = (clipped.astype(mx.float32) * tau.reshape(1, 3, 1, 1)).astype(dtype)
                        self.assertTrue(mx.array_equal(got, expected).item())
                    scalar = mi.l2_clip_fused(values, mx.array(0.5), mx.array(512.0))
                    self.assertTrue(mx.array_equal(scalar, values * 0.5).item())

    def test_l2_clip_fused_rejects_invalid_layouts(self) -> None:
        values = mx.ones((1, 3, 4, 16))
        with self.assertRaisesRegex(ValueError, "scale"):
            mi.l2_clip_fused(values, mx.ones((4, 15)), 1.0)
        with self.assertRaisesRegex(ValueError, "tau"):
            mi.l2_clip_fused(values, mx.ones((1,)), 1.0, mx.ones((2,)))
        with self.assertRaisesRegex(ValueError, "divisible"):
            mi.l2_clip_fused(values[..., :15], mx.ones((1,)), 1.0)

    def test_attn_res_parity(self) -> None:
        mx.random.seed(107)
        rows, q_cnt, h = 32, 2, 2048
        b0 = (mx.random.normal((rows, h)) * 0.2).astype(mx.float32)
        b1 = (mx.random.normal((rows, h)) * 0.2).astype(mx.float32)
        p = (mx.random.normal((rows, h)) * 0.2).astype(mx.float32)
        query = (mx.random.normal((q_cnt, h)) * 0.2).astype(mx.float32)
        scale = h ** -0.5
        got = mi.attn_res(b0, b1, p, query, scale)
        stacked = mx.stack([b0, b1, p], axis=1)  # [R, 3, H]
        logits = mx.sum(stacked[:, :, None, :] * query[None, None, :, :], axis=-1) * scale
        w = mx.softmax(logits, axis=1, precise=True)
        ref = mx.sum(w[:, :, :, None] * stacked[:, :, None, :], axis=1)
        mx.eval(got, ref)
        self.assertLessEqual(float(mx.max(mx.abs(got - ref)).item()), 1e-5)

    def test_attn_res_streams(self) -> None:
        mx.random.seed(108)
        for count in (2, 3, 4, 5):
            for width in (257, 2304):
                with self.subTest(count=count, width=width):
                    streams = tuple(mx.random.normal((3, width)) for _ in range(count))
                    query = mx.random.normal((3, width))
                    scale = width ** -0.5
                    actual = mi.attn_res_streams(streams, query, scale)
                    stacked = mx.stack(streams, axis=1)
                    scores = mx.sum(stacked[:, :, None, :] * query[None, None, :, :], axis=-1) * scale
                    weights = mx.softmax(scores, axis=1, precise=True)
                    expected = mx.sum(weights[..., None] * stacked[:, :, None, :], axis=1)
                    self.assertEqual(actual.shape, (3, 3, width))
                    self.assertLess(mx.max(mx.abs(actual - expected)).item(), 1e-5)
        with self.assertRaisesRegex(ValueError, "two to five"):
            mi.attn_res_streams(streams[:1], query, scale)
        with self.assertRaisesRegex(ValueError, "matching"):
            mi.attn_res(streams[0], streams[1][:1], streams[2], query, scale)

    def test_attn_res_batched_decode_and_prefill(self) -> None:
        mx.random.seed(110)
        width = 2304
        query = mx.random.normal((4, width))
        for rows in (8, 10):
            streams = tuple(mx.random.normal((2, rows // 2, width + 8))[..., :width] for _ in range(5))
            flat = tuple(source.reshape(rows, width) for source in streams)
            expected = mi.attn_res_streams(flat, query, width ** -0.5)
            actual = mi.attn_res_mix(streams[:-1], streams[-1], query, width ** -0.5)
            self.assertEqual(actual.shape, (2, rows // 2, 4, width))
            self.assertTrue(mx.array_equal(actual.reshape(expected.shape), expected).item())

    def test_h3_gate_adaln_bf16_parity(self) -> None:
        mx.random.seed(201)
        rows, width, slots = 32, 1024, 6
        res = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
        br = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
        mod = (mx.random.normal((2, slots, width)) * 0.1).astype(mx.bfloat16)
        rmap = mx.array([r % 2 for r in range(rows)], dtype=mx.uint32)
        w = (mx.random.normal((width,)) * 0.1 + 1.0).astype(mx.bfloat16)
        gr, out = mi.h3_gate_adaln_bf16(res, br, mod, rmap, w, mod, gate_slot=2, shift_slot=3, scale_slot=4, eps=1e-6)
        g = mod[rmap, 2, :]
        sh = mod[rmap, 3, :]
        sc = mod[rmap, 4, :]
        ref_gr = (res.astype(mx.float32) + br.astype(mx.float32) * g.astype(mx.float32)).astype(mx.bfloat16)
        gr_f = ref_gr.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(gr_f * gr_f, axis=-1, keepdims=True) + 1e-6)
        ref_nrm = gr_f * inv * w.astype(mx.float32)
        ref_out = (ref_nrm * (1.0 + sc.astype(mx.float32)) + sh.astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(gr, out, ref_gr, ref_out)
        self.assertEqual(float(mx.max(mx.abs(gr.astype(mx.float32) - ref_gr.astype(mx.float32))).item()), 0.0)
        self.assertLessEqual(float(mx.max(mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32))).item()), 2e-2)

    def test_h3_qkv_rope_bf16_parity(self) -> None:
        mx.random.seed(202)
        seq, heads, d, rh = 32, 12, 128, 64
        qkv = (mx.random.normal((seq, 3 * heads * d)) * 0.25).astype(mx.bfloat16)
        qw = (mx.random.normal((d,)) * 0.1 + 1.0).astype(mx.bfloat16)
        kw = (mx.random.normal((d,)) * 0.1 + 1.0).astype(mx.bfloat16)
        ang = mx.random.normal((seq, rh)).astype(mx.float32)
        rcos = mx.cos(ang).astype(mx.bfloat16)
        rsin = mx.sin(ang).astype(mx.bfloat16)
        q, k, v = mi.h3_qkv_rope_bf16(qkv, qw, kw, rcos, rsin, num_heads=heads, grouped=False, eps=1e-6)
        q_raw, k_raw, v_ref = mx.split(qkv.reshape(seq, 3, heads, d), 3, axis=1)
        qf = q_raw.squeeze(1).astype(mx.float32)
        kf = k_raw.squeeze(1).astype(mx.float32)
        q_n = qf * mx.rsqrt(mx.mean(qf * qf, axis=-1, keepdims=True) + 1e-6) * qw.astype(mx.float32)
        k_n = kf * mx.rsqrt(mx.mean(kf * kf, axis=-1, keepdims=True) + 1e-6) * kw.astype(mx.float32)
        c = rcos.astype(mx.float32)[:, None, :]
        s = rsin.astype(mx.float32)[:, None, :]
        q_ref = mx.concatenate([q_n[..., :rh] * c - q_n[..., rh:] * s, q_n[..., rh:] * c + q_n[..., :rh] * s], axis=-1).astype(mx.bfloat16)
        k_ref = mx.concatenate([k_n[..., :rh] * c - k_n[..., rh:] * s, k_n[..., rh:] * c + k_n[..., :rh] * s], axis=-1).astype(mx.bfloat16)
        mx.eval(q, k, v, q_ref, k_ref, v_ref)
        self.assertEqual(float(mx.max(mx.abs(v.astype(mx.float32) - v_ref.squeeze(1).astype(mx.float32))).item()), 0.0)
        self.assertLessEqual(float(mx.max(mx.abs(q.astype(mx.float32) - q_ref.astype(mx.float32))).item()), 2e-2)
        self.assertLessEqual(float(mx.max(mx.abs(k.astype(mx.float32) - k_ref.astype(mx.float32))).item()), 2e-2)

    def test_layer_norm_modulate_4096_parity(self) -> None:
        mx.random.seed(203)
        t = 16
        x = (mx.random.normal((1, t, 4096)) * 0.25).astype(mx.bfloat16)
        mod = (mx.random.normal((1, t, 4096)) * 0.1).astype(mx.bfloat16)
        got = mi.layer_norm_modulate_4096(x, mod)
        ref = mx.fast.layer_norm(x, None, None, 1e-6) * (mx.array(1.0, dtype=mx.bfloat16) + mod)
        mx.eval(got, ref)
        diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLessEqual(diff, 2e-2)

    def test_gated_residual_layer_norm_modulate_4096_parity(self) -> None:
        mx.random.seed(204)
        t = 16
        x = (mx.random.normal((1, t, 4096)) * 0.25).astype(mx.bfloat16)
        a = (mx.random.normal((1, t, 4096)) * 0.25).astype(mx.bfloat16)
        gate_mod = (mx.random.normal((1, t, 8192)) * 0.2).astype(mx.bfloat16)
        mod = (mx.random.normal((1, t, 4096)) * 0.1).astype(mx.bfloat16)
        x1, out = mi.gated_residual_layer_norm_modulate_4096(x, a, gate_mod, mod)
        ref_x1 = x + mx.tanh(gate_mod[:, :, 4096:]).astype(mx.bfloat16) * a
        ref_out = mx.fast.layer_norm(ref_x1, None, None, 1e-6) * (mx.array(1.0, dtype=mx.bfloat16) + mod)
        mx.eval(x1, out, ref_x1, ref_out)
        self.assertEqual(float(mx.max(mx.abs(x1.astype(mx.float32) - ref_x1.astype(mx.float32))).item()), 0.0)
        self.assertLessEqual(float(mx.max(mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32))).item()), 2e-2)

    def test_h3_quantize_bf16_int8_rows_parity(self) -> None:
        mx.random.seed(205)
        x = (mx.random.normal((32, 1024)) * 1.5).astype(mx.bfloat16)
        q, s = mi.h3_quantize_bf16_int8_rows(x)
        xf = x.astype(mx.float32)
        ma = mx.max(mx.abs(xf), axis=-1, keepdims=True)
        ref_s = mx.where(ma > 0, ma / 127.0, 1.0 / 127.0).squeeze(-1)
        inv = mx.where(ma > 0, 127.0 / ma, 127.0)
        ref_q = mx.clip(mx.round(xf * inv), -127, 127).astype(mx.int8)
        mx.eval(q, s, ref_q, ref_s)
        self.assertLessEqual(float(mx.max(mx.abs(s - ref_s)).item()), 1e-6)
        self.assertLessEqual(int(mx.max(mx.abs(q.astype(mx.int32) - ref_q.astype(mx.int32))).item()), 1)

    def test_h3_gate_adaln_quantize_int8_parity(self) -> None:
        mx.random.seed(206)
        rows, width, slots = 32, 1024, 6
        res = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
        br = (mx.random.normal((rows, width)) * 0.25).astype(mx.bfloat16)
        mod = (mx.random.normal((2, slots, width)) * 0.1).astype(mx.bfloat16)
        rmap = mx.array([r % 2 for r in range(rows)], dtype=mx.uint32)
        w = (mx.random.normal((width,)) * 0.1 + 1.0).astype(mx.bfloat16)
        gr, q, s = mi.h3_gate_adaln_quantize_int8(res, br, mod, rmap, w, mod, gate_slot=2, shift_slot=3, scale_slot=4, eps=1e-6)
        ref_gr, ref_adaln = mi.h3_gate_adaln_bf16(res, br, mod, rmap, w, mod, gate_slot=2, shift_slot=3, scale_slot=4, eps=1e-6)
        ref_q, ref_s = mi.h3_quantize_bf16_int8_rows(ref_adaln)
        mx.eval(gr, q, s, ref_gr, ref_q, ref_s)
        self.assertEqual(float(mx.max(mx.abs(gr.astype(mx.float32) - ref_gr.astype(mx.float32))).item()), 0.0)
        self.assertLessEqual(float(mx.max(mx.abs(s - ref_s)).item()), 1e-5)
        self.assertLessEqual(int(mx.max(mx.abs(q.astype(mx.int32) - ref_q.astype(mx.int32))).item()), 1)

    def test_paged_attention_decode_parity(self) -> None:
        mx.random.seed(207)
        batch, hq, hkv, d, block_size, num_blocks, max_blocks = 2, 16, 4, 128, 16, 32, 8
        ctx_lens = [45, 29]
        bt_list = [[5, 2, 19, 0, 0, 0, 0, 0], [11, 7, 0, 0, 0, 0, 0, 0]]
        q = (mx.random.normal((batch, hq, d)) * 0.25).astype(mx.bfloat16)
        kc = (mx.random.normal((num_blocks, block_size, hkv, d)) * 0.25).astype(mx.bfloat16)
        vc = (mx.random.normal((num_blocks, block_size, hkv, d)) * 0.25).astype(mx.bfloat16)
        bt = mx.array(bt_list, dtype=mx.int32)
        cl = mx.array(ctx_lens, dtype=mx.int32)
        scale = d ** -0.5
        got = mi.paged_attention_decode(q, kc, vc, bt, cl, scale=scale)
        mx.eval(got)
        # Reference per sequence
        refs = []
        gqa = hq // hkv
        for b in range(batch):
            L = ctx_lens[b]
            blks = [bt_list[b][t // block_size] for t in range(L)]
            offs = [t % block_size for t in range(L)]
            kb = kc[mx.array(blks), mx.array(offs)].astype(mx.float32)  # [L, HKV, D]
            vb = vc[mx.array(blks), mx.array(offs)].astype(mx.float32)
            kb = mx.repeat(kb, gqa, axis=1).transpose(1, 0, 2)  # [HQ, L, D]
            vb = mx.repeat(vb, gqa, axis=1).transpose(1, 0, 2)
            qb = q[b].astype(mx.float32)[:, None, :] * scale  # [HQ, 1, D]
            w = mx.softmax(mx.matmul(qb, kb.transpose(0, 2, 1)), axis=-1)
            refs.append(mx.matmul(w, vb).squeeze(1).astype(mx.bfloat16))
        ref = mx.stack(refs, axis=0)
        mx.eval(ref)
        diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLessEqual(diff, 2e-2)

if __name__ == "__main__":
    unittest.main()
