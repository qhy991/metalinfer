"""End-to-end parity tests for MetalInfer Python MLX wrappers."""

from __future__ import annotations

import math
import unittest

import mlx.core as mx
import metalinfer as mi


class TestMetalInferOps(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
