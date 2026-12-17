"""Direct MLX reference for the unmasked single-token GDN operator."""
import unittest

import mlx.core as mx
import mlx.nn as nn
import metalinfer as mi


def _fixture(hk, hv, dtype):
    mx.random.seed(312)
    channels = (2 * hk + hv) * 128

    def random(shape, d=mx.bfloat16):
        return (0.3 * mx.random.normal(shape)).astype(d)

    return [random((1, 1, channels)), random((1, 1, hv, 128)),
            random((1, 1, hv)), random((1, 1, hv)), random((1, 3, channels)),
            random((channels, 4, 1)), random((1, hv, 128, 128), mx.float32),
            random((hv,), dtype), random((hv,)), random((128,), dtype)]


def _reference(qkv, z, a, b, history, taps, state, a_log, dt_bias, norm_weight, eps, *, qwen4=False):
    hv = a.shape[-1]
    hk = (qkv.shape[-1] // 128 - hv) // 2
    window = mx.concatenate([history, qkv], axis=1)
    conv = nn.silu(mx.conv1d(window, taps, groups=window.shape[-1]))
    q, k, v = mx.split(conv.reshape(1, -1, 128), [hk, 2 * hk], axis=1)
    if qwen4:
        q, k, a = (value.astype(mx.float32) for value in (q, k, a))
    q = mx.fast.rms_norm(q, None, 1e-6 / 128) / 128
    k = mx.fast.rms_norm(k, None, 1e-6 / 128) * (128**-0.5)
    q = mx.repeat(q.astype(mx.float32), hv // hk, axis=1)
    k = mx.repeat(k.astype(mx.float32), hv // hk, axis=1)
    decay = mx.exp(-mx.exp(a_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
    decayed = state * decay.reshape(1, hv, 1, 1)
    delta = (v - mx.sum(decayed * k[:, :, None], axis=-1)) * mx.sigmoid(b).reshape(1, hv, 1)
    updated = decayed + k[:, :, None] * delta[..., None]
    y = mx.sum(updated * q[:, :, None], axis=-1).reshape(z.shape).astype(qkv.dtype)
    normalized = mx.fast.rms_norm(y, norm_weight, eps)
    gate = mx.sigmoid if qwen4 else nn.silu
    result = normalized.astype(mx.float32) * gate(z.astype(mx.float32))
    return result.astype(qkv.dtype), window[:, 1:], updated


class TestGDN(unittest.TestCase):
    def test_inline_gate_projections(self):
        for k, hv, variant in ((1024, 16, "qwen3_5"), (2048, 32, "qwen4"), (4096, 32, "qwen3_5")):
            qkv, z, _, _, *cache = _fixture(16, hv, mx.bfloat16)
            def weights():
                w = (0.02 * mx.random.normal((hv, k))).astype(mx.bfloat16)
                return mx.quantize(w, bits=4, group_size=64) if k == 4096 else w

            a, b = weights(), weights()
            for _ in range(8):
                x = mx.random.normal((1, 1, k)).astype(mx.bfloat16)
                def project(w):
                    if k == 4096:
                        return mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=4)
                    return x @ w.T

                ref = mi.gdn_decode_step(qkv, z, project(a), project(b), *cache, variant=variant)
                got = mi.gdn_decode_step(qkv, z, a, b, *cache, variant=variant, gate_input=x)
                for index, (actual, expected) in enumerate(zip(got, ref)):
                    self.assertTrue(mx.array_equal(actual, expected).item(), (k, index))
            for bad in (x[..., :-1], x.astype(mx.float32), x[0], None):
                with self.assertRaises(ValueError):
                    mi.gdn_decode_step(qkv, z, a, b, *cache, variant=variant, gate_input=bad)

    def test_qwen4_grouped_decode_and_prefill(self):
        for hk, hv in ((1, 2), (16, 32)):
            args = _fixture(hk, hv, mx.bfloat16)
            qkv, z, a, b, history, taps, state, log_rate, bias, weight = args
            got = mi.gdn_decode_step(*args, variant="qwen4")
            expected = _reference(*args, 1e-6, qwen4=True)
            self.assertTrue(mx.array_equal(got[1], expected[1]).item())
            self.assertLess(mx.max(mx.abs(got[2] - expected[2])).item(), 1e-6)
            self.assertLess(mx.max(mx.abs(got[0] - expected[0])).item(), 2e-3)

            q, k, v, g, beta, next_history = mi.gdn_prefill_inputs(
                qkv, a, b, history, taps, log_rate, bias, variant="qwen4")
            self.assertEqual([q.dtype, k.dtype, g.dtype], [mx.float32] * 3)
            y, next_state = mi.gated_delta_prefill(q, k, v, g, beta, state)
            out = mi.gdn_output(y, z, weight, variant="qwen4")
            for left, right in zip((out, next_history, next_state), got):
                self.assertTrue(mx.array_equal(left, right).item())

    def test_qwen4_inputs_and_sigmoid(self):
        hk, hv, length = 2, 4, 129
        _, _, _, _, history, taps, _, log_rate, bias, weight = _fixture(hk, hv, mx.bfloat16)
        x, a, b = [mx.random.normal((1, length, n)).astype(mx.bfloat16) for n in (taps.shape[0], hv, hv)]
        window = mx.concatenate([history, x], axis=1)
        conv = nn.silu(mx.conv1d(window, taps, groups=taps.shape[0]))
        q, k, v = mx.split(conv.reshape(1, length, -1, 128), [hk, 2 * hk], axis=2)
        q = mx.fast.rms_norm(q.astype(mx.float32), None, 1e-6 / 128) / 128
        k = mx.fast.rms_norm(k.astype(mx.float32), None, 1e-6 / 128) * (128**-0.5)
        g = mx.exp(-mx.exp(log_rate.astype(mx.float32)) * nn.softplus(a.astype(mx.float32) + bias))
        got = mi.gdn_prefill_inputs(x, a, b, history, taps, log_rate, bias, variant="qwen4")
        for i, ref in enumerate((q, k, v, g, mx.sigmoid(b), window[:, -3:])):
            self.assertEqual(got[i].dtype, ref.dtype)
            self.assertTrue(mx.array_equal(got[i], ref).item(), (i, mx.max(mx.abs(got[i] - ref)).item()))
        z = mx.random.normal(v.shape).astype(mx.bfloat16)
        ref = mx.fast.rms_norm(v, weight, 1e-6) * mx.sigmoid(z.astype(mx.float32))
        out = mi.gdn_output(v, z, weight, variant="qwen4")
        self.assertTrue(mx.array_equal(out, ref.astype(mx.bfloat16)).item())

    def test_step(self):
        for hk, hv, dtype in ((1, 1, mx.bfloat16), (2, 4, mx.float32),
                              (16, 16, mx.bfloat16), (16, 16, mx.float32)):
            args = _fixture(hk, hv, dtype)
            for eps in (1e-6, 1e-5):
                expected = _reference(*args, eps)
                y, history, state = mi.gdn_decode_step(*args, eps=eps)
                self.assertEqual((y.shape, y.dtype), (args[1].shape, mx.bfloat16))
                self.assertEqual((state.shape, state.dtype), (args[6].shape, mx.float32))
                self.assertTrue(mx.array_equal(history, expected[1]).item())
                # The independent sum uses a different tree from the packed recurrence.
                self.assertLess(mx.max(mx.abs(state - expected[2])).item(), 1e-6)
                self.assertLess(mx.max(mx.abs(y - expected[0])).item(), 2e-3)
                args[4], args[6] = history, state

    def test_invalid_metadata(self):
        args = _fixture(1, 2, mx.bfloat16)
        for i, invalid in ((0, args[0][:, :, :-1]), (1, args[1].astype(mx.float32)),
                           (2, args[2][0]), (4, args[4][:, :2]), (5, args[5][:, :3]),
                           (6, args[6].astype(mx.bfloat16)), (9, args[9][:64])):
            with self.assertRaises(ValueError):
                mi.gdn_decode_step(*args[:i], invalid, *args[i+1:])
        with self.assertRaises(ValueError):
            mi.gdn_decode_step(*args, eps=float("nan"))
        with self.assertRaises(ValueError):
            mi.gdn_decode_step(*args, variant="unknown")


class TestGatedOutput(unittest.TestCase):
    def test_fused_normalization_and_gate(self):
        mx.random.seed(125)
        for shape in [(1, 1, 1, 128), (2, 13, 5, 128), (1, 2048, 16, 128)]:
            x = mx.random.normal(shape).astype(mx.bfloat16)
            z = (mx.random.normal(shape) * 4).astype(mx.bfloat16)
            for dtype, eps in [(mx.bfloat16, 1e-6), (mx.float32, 1e-5)]:
                w = mx.random.normal((128,)).astype(dtype)
                norm = mx.fast.rms_norm(x, w, eps)
                ref = (norm.astype(mx.float32) * nn.silu(z.astype(mx.float32))).astype(x.dtype)
                y = mi.gdn_output(x, z, w, eps=eps)
                self.assertTrue(mx.array_equal(y, ref).item(), (shape, dtype, mx.sum(y != ref).item()))

    def test_invalid_inputs(self):
        x = mx.ones((1, 2, 3, 128), mx.bfloat16)
        w = mx.ones((128,))
        for args in [(x, x[:, :1], w), (x[0], x[0], w), (x, x, w[:64]),
                     (x, x.astype(mx.float32), w), (x, x, w.astype(mx.float16))]:
            with self.assertRaises(ValueError):
                mi.gdn_output(*args)
        with self.assertRaises(ValueError):
            mi.gdn_output(x, x, w, eps=0)


class TestPrefill(unittest.TestCase):
    @staticmethod
    def inputs(batch, length, hk, hv):
        mx.random.seed(428)
        random = mx.random.normal
        q = random((batch, length, hk, 128)) / 128
        k = random(q.shape) * (128 ** -0.5)
        v = random((batch, length, hv, 128))
        g = mx.sigmoid(random(v.shape[:-1]))
        beta = mx.sigmoid(random(g.shape))
        state = random((batch, hv, 128, 128))
        return [q.astype(mx.bfloat16), k.astype(mx.bfloat16), v.astype(mx.bfloat16),
                g, beta.astype(mx.bfloat16), state]

    def test_grouped_recurrence(self):
        for dims in ((1, 1, 1, 1), (2, 13, 2, 4), (1, 27, 16, 16)):
            data = self.inputs(*dims)
            q, k, v, g, beta, state = data
            repeats = dims[3] // dims[2]
            expected = []
            for t in range(dims[1]):
                state = state * g[:, t, :, None, None]
                key = mx.repeat(k[:, t].astype(mx.float32), repeats, axis=1)[:, :, None]
                query = mx.repeat(q[:, t].astype(mx.float32), repeats, axis=1)[:, :, None]
                delta = (v[:, t] - mx.sum(key * state, axis=-1)) * beta[:, t, :, None]
                state = state + key * delta[..., None]
                expected.append(mx.sum(query * state, axis=-1))
            ref = mx.stack(expected, axis=1).astype(mx.bfloat16)
            y, s = mi.gated_delta_prefill(*data)
            self.assertLess(mx.max(mx.abs(y - ref)).item(), 1e-3)
            self.assertLess(mx.max(mx.abs(s - state)).item(), 1e-6)
            for lanes in (4, 8, 16, 32):
                result, final = mi.gated_delta_prefill(*data, lanes=lanes)
                self.assertTrue(mx.array_equal(y, result).item())
                self.assertTrue(mx.array_equal(s, final).item())

    def test_chunk_state(self):
        data = self.inputs(1, 257, 2, 4)
        y, s = mi.gated_delta_prefill(*data)
        a, mid = mi.gated_delta_prefill(*(x[:, :19] for x in data[:-1]), data[-1])
        b, end = mi.gated_delta_prefill(*(x[:, 19:] for x in data[:-1]), mid)
        self.assertTrue(mx.array_equal(y, mx.concatenate([a, b], axis=1)).item())
        self.assertTrue(mx.array_equal(s, end).item())

    def test_metadata(self):
        data = self.inputs(1, 3, 2, 4)
        for i, bad in ((0, data[0][:, :0]), (1, data[1][..., :64]), (2, data[2][:, :, :3]),
                       (3, data[3].astype(mx.bfloat16)), (4, data[4][0]), (5, data[5][0])):
            with self.assertRaises(ValueError):
                mi.gated_delta_prefill(*data[:i], bad, *data[i+1:])
        with self.assertRaises(ValueError):
            mi.gated_delta_prefill(*data, lanes=3)


class TestPrefillInputs(unittest.TestCase):
    def test_conv_normalization_and_history(self):
        for batch, length, hk, hv in ((1, 1, 1, 1), (2, 2, 2, 4), (1, 13, 16, 16), (1, 129, 2, 4)):
            args = _fixture(hk, hv, mx.float32 if length > 2 else mx.bfloat16)
            _, _, _, _, history, taps, _, log_rate, bias, _ = args
            channels = taps.shape[0]
            x = mx.random.normal((batch, length, channels)).astype(mx.bfloat16)
            a = mx.random.normal((batch, length, hv)).astype(mx.bfloat16)
            b = mx.random.normal(a.shape).astype(mx.bfloat16)
            history = mx.repeat(history, batch, axis=0)
            window = mx.concatenate([history, x], axis=1)
            conv = nn.silu(mx.conv1d(window, taps, groups=channels))
            q, k, v = mx.split(conv.reshape(batch, length, -1, 128), [hk, 2*hk], axis=2)
            q = mx.fast.rms_norm(q, None, 1e-6 / 128) / 128
            k = mx.fast.rms_norm(k, None, 1e-6 / 128) * (128**-0.5)
            decay = mx.exp(-mx.exp(log_rate.astype(mx.float32)) * nn.softplus(a + bias))
            expected = (q, k, v, decay, mx.sigmoid(b), window[:, -3:])
            actual = mi.gdn_prefill_inputs(x, a, b, history, taps, log_rate, bias)
            self.assertEqual(len(actual), len(expected))
            for i, (got, ref) in enumerate(zip(actual, expected)):
                with self.subTest(batch=batch, length=length, output=i):
                    self.assertEqual(got.dtype, ref.dtype)
                    self.assertTrue(mx.array_equal(got, ref).item(),
                                    (mx.sum(got != ref).item(), mx.max(mx.abs(got - ref)).item()))

    def test_chunk_parity(self):
        args = _fixture(1, 4, mx.bfloat16)
        _, _, _, _, history, taps, _, log_rate, bias, _ = args
        chunk = [mx.random.normal((1, 17, c)).astype(mx.bfloat16) for c in (768, 4, 4)]
        whole = mi.gdn_prefill_inputs(*chunk, history, taps, log_rate, bias)
        parts = []
        for start, end in ((0, 2), (2, 16), (16, 17)):
            parts.append(mi.gdn_prefill_inputs(*(x[:, start:end] for x in chunk),
                                               history, taps, log_rate, bias))
            history = parts[-1][-1]
        self.assertTrue(mx.array_equal(history, whole[-1]).item())
        for i in range(5):
            self.assertTrue(mx.array_equal(whole[i], mx.concatenate([p[i] for p in parts], axis=1)).item())


class TestGroupedPrep(unittest.TestCase):
    def test_shared_keys(self):
        x = mx.random.normal((7, 2 * 2 * 64 + 8 * 32)).astype(mx.bfloat16)
        w = mx.random.normal((x.shape[-1], 4)).astype(mx.bfloat16)
        kw = dict(num_k_heads=2, num_v_heads=8, head_k_dim=64, head_v_dim=32)
        q, k, v = mi.gdn_fused_prep(x, w, **kw)
        self.assertEqual(v.shape, (7, 8, 32))
        for h in range(4):
            cols = mx.concatenate([mx.arange(256), mx.arange(256 + h*64, 320 + h*64)])
            a, b, c = mi.gdn_fused_prep(x[:, cols], w[cols], **{**kw, "num_v_heads": 2})
            for got, expected in ((a, q), (b, k), (c, v[:, 2*h:2*h+2])):
                self.assertTrue(mx.array_equal(got, expected).item())
        for bad in (w[:-1], w.T, w[:, :0]):
            with self.assertRaises(ValueError):
                mi.gdn_fused_prep(x, bad, **kw)
        with self.assertRaises(ValueError):
            mi.gdn_fused_prep(x, w, **{**kw, "num_k_heads": 0})


class TestInputGemv(unittest.TestCase):
    def test_separate_projection_rounding(self):
        mx.random.seed(926)
        for hk, hv, k in ((16, 16, 1024), (2, 6, 384), (4, 4, 128)):
            with self.subTest(hk=hk, hv=hv, k=k):
                ws = [(mx.random.normal((n, k)) * 0.025).astype(mx.bfloat16)
                      for n in ((2 * hk + hv) * 128, hv * 128, hv, hv)]
                for _ in range(4):
                    x = mx.random.normal((1, 1, k)).astype(mx.bfloat16)
                    got = mi.gdn_input_gemv(x, *ws)
                    self.assertEqual(got[1].shape, (1, 1, hv, 128))
                    for w, y in zip(ws, got, strict=True):
                        ref = x @ w.T
                        self.assertTrue(mx.array_equal(y.reshape(ref.shape), ref).item())

    def test_reject_wrong_shape_or_precision(self):
        x = mx.ones((1, 1, 1024), mx.bfloat16)
        w, z, a = [mx.ones((n, 1024), mx.bfloat16) for n in (1536, 512, 4)]
        for args in ((x[0], w, z, a, a), (x, w, z, a, a.astype(mx.float16)),
                     (x, w[:-1], z, a, a), (x, w, z, a, a[:, :-1]), (x, w, w, a, a)):
            with self.assertRaises(ValueError):
                mi.gdn_input_gemv(*args)
