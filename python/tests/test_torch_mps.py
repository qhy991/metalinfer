"""End-to-end PyTorch MPS parity & in-place tests for MetalInfer."""
from __future__ import annotations

import math
import unittest

try:
    import torch
    import torch.nn.functional as F
    HAS_MPS = torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
except ImportError:
    HAS_MPS = False

if HAS_MPS:
    import metalinfer.torch as mit


@unittest.skipUnless(HAS_MPS, "PyTorch MPS with compile_shader not available")
class TestMetalInferTorchMPS(unittest.TestCase):
    def test_lossless_projection_groups_offsets_and_swiglu(self):
        torch.manual_seed(702)
        for k, n in ((128, 17), (1024, 3072), (2048, 514), (2048, 512)):
            w = (torch.randn(k, n, device="mps") * 0.02).to(torch.bfloat16).T
            u = (torch.randn(n, k, device="mps") * 0.02).to(torch.bfloat16)
            w[0, 2] = 2.0**-66
            w[-1, -3] = -(2.0**-80)
            u[1::5, 1] = 0
            v = torch.randn(k + 1, dtype=torch.bfloat16, device="mps")[1:]
            plain, both = mit.LosslessBF16(w), mit.LosslessBF16(w, u)
            self.assertGreater(plain.nbytes, 0)
            self.assertGreater(both.nbytes, plain.nbytes)
            # The shared Metal reduction and BF16 sigmoid can round
            # differently from MPS matmul and fused SiLU.
            g = F.linear(v.float(), w.float()).to(torch.bfloat16)
            up = F.linear(v.float(), u.float()).to(torch.bfloat16)
            expected = F.silu(g) * up
            torch.testing.assert_close(plain(v), g, rtol=0.01, atol=2e-4)
            torch.testing.assert_close(both(v), expected, rtol=0.02, atol=1e-3)
            if k == 128:
                basis = torch.eye(k, device="mps", dtype=torch.bfloat16).reshape(2, 64, k)
                saved = w.T.clone()
                w.zero_()
                self.assertTrue(torch.equal(plain(basis).reshape(k, n), saved))

    def test_lossless_vocab_tail_and_validation(self):
        w = torch.ones((65537, 128), device="mps", dtype=torch.bfloat16)
        x = torch.ones((1, 1, 256), device="mps", dtype=torch.bfloat16)[:, :, ::2]
        w[-1] = 2
        op = mit.LosslessBF16(w)
        self.assertLess(op.nbytes, w.nbytes)
        self.assertTrue(torch.equal(op(x), F.linear(x, w)))
        for bad in (w[0], w[:, :-1], w[:0], w[:1].float(), w[:1].cpu()):
            with self.assertRaises(ValueError):
                mit.LosslessBF16(bad)
            with self.assertRaises(ValueError):
                mit.LosslessBF16(w, bad)
        for bad in (x[..., 1:], x.float(), x.cpu(), x[:0], x.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                op(bad)

    def test_lossless_fused_silu_rounds_after_activation(self):
        # One nonzero input column makes the projection exact, so this
        # isolates the SiLU rounding boundary from the reduction order.
        gate = torch.ones((257, 128), device="mps", dtype=torch.bfloat16)
        up = torch.ones_like(gate)
        gate[:, 0] = torch.linspace(-4.0, 4.0, 257, device="mps")
        x = torch.zeros((1, 128), device="mps", dtype=torch.bfloat16)
        x[0, 0] = 1.0
        op = mit.LosslessBF16(gate, up)
        self.assertTrue(torch.equal(op(x), F.silu(gate[:, :1].T)))

    def test_paged_kv_write_true_inplace_zero_copy(self) -> None:
        torch.manual_seed(1)
        num_tokens, num_blocks, block_size, hkv, d = 6, 16, 16, 4, 128
        key = torch.randn((num_tokens, hkv, d), dtype=torch.bfloat16, device="mps")
        val = torch.randn((num_tokens, hkv, d), dtype=torch.bfloat16, device="mps")
        k_cache = torch.zeros((num_blocks, block_size, hkv, d), dtype=torch.bfloat16, device="mps")
        v_cache = torch.zeros((num_blocks, block_size, hkv, d), dtype=torch.bfloat16, device="mps")
        slots = torch.tensor([0, 17, -1, 63, 128, 255], dtype=torch.int32, device="mps")

        k_ptr, v_ptr = k_cache.data_ptr(), v_cache.data_ptr()
        ko, vo = mit.paged_kv_write(key, val, k_cache, v_cache, slots)
        torch.mps.synchronize()
        self.assertEqual(ko.data_ptr(), k_ptr)
        self.assertEqual(vo.data_ptr(), v_ptr)

        for tok, s in enumerate(slots.tolist()):
            if s < 0:
                continue
            b, o = s // block_size, s % block_size
            self.assertTrue(torch.equal(k_cache[b, o], key[tok]))
            self.assertTrue(torch.equal(v_cache[b, o], val[tok]))

    def test_low_precision_inputs_match_explicit_promotion(self):
        torch.manual_seed(31)
        x = torch.randn((1, 9, 64), device="mps", dtype=torch.bfloat16)
        for dtype in (torch.float16, torch.bfloat16):
            w = torch.randn((64, 3), device="mps", dtype=dtype)
            logits = torch.randn((3, 4097), device="mps", dtype=dtype)
            self.assertTrue(torch.equal(
                mit.causal_depthwise_conv(x, w), mit.causal_depthwise_conv(x, w.float())
            ))
            self.assertTrue(torch.equal(
                mit.sample_gumbel(logits, 42), mit.sample_gumbel(logits.float(), 42)
            ))

    def test_invalid_metadata_fails_before_dispatch(self):
        q = torch.ones((1, 1, 32), device="mps")
        cache = torch.zeros((1, 16, 1, 32), device="mps")
        slots = torch.tensor([0], device="mps")
        with self.assertRaisesRegex(ValueError, "slot_mapping"):
            mit.paged_kv_write(q, q, cache, cache, slots[:0])
        with self.assertRaisesRegex(ValueError, "dtype"):
            mit.paged_kv_write(q, q.half(), cache, cache, slots)
        with self.assertRaisesRegex(ValueError, "dtype"):
            mit.paged_attention_decode(q, cache, cache.half(), slots[None], slots)
        with self.assertRaisesRegex(ValueError, "temperature"):
            mit.sample_gumbel(q[0], 42, temperature=float("nan"))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            mit.causal_depthwise_conv(q[:, :0], q[0].T)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            mit.attn_res(q[0], q[0], q[0], q[0, :0], 1.0)

    def test_moe_swiglu_scaled_row_contract(self):
        y = torch.arange(24, device="mps", dtype=torch.float32).reshape(2, 3, 4)
        ids = torch.zeros((2, 3), device="mps", dtype=torch.int32)
        scales = torch.ones(1, device="mps")
        for bad in (y[..., :3], y[:0], y[..., :0]):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                mit.moe_swiglu_scaled(bad)
        for options in (dict(expert_indices=ids), dict(global_scales=scales)):
            with self.assertRaisesRegex(ValueError, "together"):
                mit.moe_swiglu_scaled(y, **options)
        for idx, gs in ((ids[:1], scales), (ids, scales[:0])):
            with self.assertRaisesRegex(ValueError, "per row"):
                mit.moe_swiglu_scaled(y, expert_indices=idx, global_scales=gs)
        actual = mit.moe_swiglu_scaled(y, expert_indices=ids, global_scales=scales)
        expected = mit.moe_swiglu_scaled(y.reshape(6, 4)).reshape(2, 3, 2)
        self.assertTrue(torch.equal(actual, expected))

    def test_paged_attention_decode_parity(self) -> None:
        torch.manual_seed(2)
        batch, hq, hkv, d, block_size, num_blocks, max_blocks = 2, 16, 4, 128, 16, 32, 8
        ctx_lens = [53, 31]
        bt_list = [[4, 1, 18, 25, 0, 0, 0, 0], [9, 12, 0, 0, 0, 0, 0, 0]]
        q = (torch.randn((batch, hq, d), device="mps") * 0.25).to(torch.bfloat16)
        kc = (torch.randn((num_blocks, block_size, hkv, d), device="mps") * 0.25).to(torch.bfloat16)
        vc = (torch.randn((num_blocks, block_size, hkv, d), device="mps") * 0.25).to(torch.bfloat16)
        bt = torch.tensor(bt_list, dtype=torch.int32, device="mps")
        cl = torch.tensor(ctx_lens, dtype=torch.int32, device="mps")
        scale = d ** -0.5

        got = mit.paged_attention_decode(q, kc, vc, bt, cl, scale=scale)
        gqa = hq // hkv
        refs = []
        for b in range(batch):
            L = ctx_lens[b]
            blks = torch.tensor([bt_list[b][t // block_size] for t in range(L)], device="mps")
            offs = torch.tensor([t % block_size for t in range(L)], device="mps")
            kb = kc[blks, offs].float().repeat_interleave(gqa, dim=1).transpose(0, 1)
            vb = vc[blks, offs].float().repeat_interleave(gqa, dim=1).transpose(0, 1)
            qb = q[b].float().unsqueeze(1) * scale
            w = torch.softmax(torch.bmm(qb, kb.transpose(1, 2)), dim=-1)
            refs.append(torch.bmm(w, vb).squeeze(1).to(torch.bfloat16))
        ref = torch.stack(refs, dim=0)
        torch.mps.synchronize()
        diff = (got.float() - ref.float()).abs().max().item()
        self.assertLessEqual(diff, 2e-2)
        for splits in (2, 17, 64):
            y = mit.paged_attention_decode(q, kc, vc, bt, cl, scale=scale, splits=splits)
            self.assertLessEqual((y.float() - ref.float()).abs().max().item(), 2e-2)
        bt[0, 0] = -1
        bt[0, 1] = num_blocks
        bt[0, 2] = 9
        cl[0] = 33
        cl[1] = 0
        y = mit.paged_attention_decode(q, kc, vc, bt, cl, splits=8)
        self.assertTrue(torch.equal(y[0], vc[9, 0].repeat_interleave(gqa, dim=0)))
        self.assertTrue((y[1] == 0).all().item())

    def test_h3_quantize_bf16_int8_rows_parity(self) -> None:
        torch.manual_seed(3)
        x = (torch.randn((32, 1024), device="mps") * 1.5).to(torch.bfloat16)
        q, s = mit.h3_quantize_bf16_int8_rows(x)
        xf = x.float()
        ma = xf.abs().amax(dim=-1, keepdim=True)
        ref_s = torch.where(ma > 0, ma / 127.0, 1.0 / 127.0).squeeze(-1)
        inv = torch.where(ma > 0, 127.0 / ma, 127.0)
        ref_q = torch.clamp(torch.round(xf * inv), -127, 127).to(torch.int8)
        torch.mps.synchronize()
        self.assertLessEqual((s - ref_s).abs().max().item(), 1e-6)
        self.assertLessEqual((q.int() - ref_q.int()).abs().max().item(), 1)

    def test_h3_qkv_rope_bf16_parity(self) -> None:
        torch.manual_seed(4)
        seq, heads, d, rh = 32, 12, 128, 64
        qkv = (torch.randn((seq, 3 * heads * d), device="mps") * 0.25).to(torch.bfloat16)
        qw = (torch.randn((d,), device="mps") * 0.1 + 1.0).to(torch.bfloat16)
        kw = (torch.randn((d,), device="mps") * 0.1 + 1.0).to(torch.bfloat16)
        ang = torch.randn((seq, rh), device="mps")
        rc, rs = torch.cos(ang).to(torch.bfloat16), torch.sin(ang).to(torch.bfloat16)
        q, k, v = mit.h3_qkv_rope_bf16(qkv, qw, kw, rc, rs, num_heads=heads)
        q_raw, k_raw, v_ref = qkv.reshape(seq, 3, heads, d).unbind(dim=1)
        qf, kf = q_raw.float(), k_raw.float()
        qn = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * qw.float()
        kn = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * kw.float()
        c, s = rc.float().unsqueeze(1), rs.float().unsqueeze(1)
        q_ref = torch.cat([qn[..., :rh] * c - qn[..., rh:] * s, qn[..., rh:] * c + qn[..., :rh] * s], dim=-1).to(torch.bfloat16)
        k_ref = torch.cat([kn[..., :rh] * c - kn[..., rh:] * s, kn[..., rh:] * c + kn[..., :rh] * s], dim=-1).to(torch.bfloat16)
        torch.mps.synchronize()
        self.assertTrue(torch.equal(v, v_ref))
        self.assertLessEqual((q.float() - q_ref.float()).abs().max().item(), 2e-2)
        self.assertLessEqual((k.float() - k_ref.float()).abs().max().item(), 2e-2)

    def test_h3_simd_norm(self) -> None:
        torch.manual_seed(321)
        heads, rows, half = 7, 15, 32
        qkv, qw, kw, rc, rs = [torch.randn(shape, device="mps", dtype=torch.bfloat16)
                               for shape in ((rows, heads * 384), (128,), (128,), (rows, half), (rows, half))]
        q, k, v = mit.h3_qkv_rope_bf16(qkv, qw, kw, rc, rs, num_heads=heads, grouped=True, norm_mode="mlx")
        raw_q, raw_k, raw_v = qkv.reshape(rows, heads, 3, 128).unbind(dim=2)
        self.assertTrue(torch.equal(v, raw_v))
        c, s = rc.float()[:, None], rs.float()[:, None]
        for got, raw, w in ((q, raw_q, qw), (k, raw_k, kw)):
            x = raw.float()
            unit = (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)).bfloat16()
            a, b, tail = (unit * w).float().split([half, half, 128 - 2 * half], dim=-1)
            expected = torch.cat((a * c - b * s, b * c + a * s, tail), dim=-1).bfloat16()
            self.assertTrue(torch.equal(got, expected))

    def test_h3_gate_adaln_and_quantize_int8_parity(self) -> None:
        torch.manual_seed(5)
        rows, width, slots = 32, 1024, 6
        res = (torch.randn((rows, width), device="mps") * 0.25).to(torch.bfloat16)
        br = (torch.randn((rows, width), device="mps") * 0.25).to(torch.bfloat16)
        mod = (torch.randn((2, slots, width), device="mps") * 0.1).to(torch.bfloat16)
        rmap = torch.tensor([r % 2 for r in range(rows)], dtype=torch.int32, device="mps")
        w = (torch.randn((width,), device="mps") * 0.1 + 1.0).to(torch.bfloat16)

        gr, out = mit.h3_gate_adaln_bf16(res, br, mod, rmap, w, mod)
        gr2, q, s = mit.h3_gate_adaln_quantize_int8(res, br, mod, rmap, w, mod)
        ref_q, ref_s = mit.h3_quantize_bf16_int8_rows(out)

        g = mod[rmap, 2, :].float()
        sh = mod[rmap, 3, :].float()
        sc = mod[rmap, 4, :].float()
        ref_gr = (res.float() + br.float() * g).to(torch.bfloat16)
        gf = ref_gr.float()
        ref_out = (gf * torch.rsqrt(gf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float() * (1.0 + sc) + sh).to(torch.bfloat16)
        torch.mps.synchronize()
        self.assertTrue(torch.equal(gr, ref_gr))
        self.assertTrue(torch.equal(gr2, ref_gr))
        self.assertLessEqual((out.float() - ref_out.float()).abs().max().item(), 2e-2)
        self.assertLessEqual((s - ref_s).abs().max().item(), 1e-5)
        self.assertLessEqual((q.int() - ref_q.int()).abs().max().item(), 1)

    def test_gdn_fused_prep_and_causal_conv_parity(self) -> None:
        torch.manual_seed(6)
        length, hk, hv, dk, dv, s = 24, 4, 4, 64, 64, 4
        c = 2 * hk * dk + hv * dv
        x = (torch.randn((1, length, c), device="mps") * 0.25).to(torch.bfloat16)
        w = (torch.randn((c, s), device="mps") * 0.25).to(torch.bfloat16)
        q, k, v = mit.gdn_fused_prep(x, w, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv)
        conv_out = mit.causal_depthwise_conv(x, w.float())

        x_ncl = F.pad(x.float().transpose(1, 2), (s - 1, 0))
        conv_ref = F.conv1d(x_ncl, w.float().unsqueeze(1), groups=c).transpose(1, 2)
        act = F.silu(conv_ref)
        kd = hk * dk
        qr = act[:, :, :kd].reshape(1, length, hk, dk)
        kr = act[:, :, kd : 2 * kd].reshape(1, length, hk, dk)
        v_ref = act[:, :, 2 * kd :].reshape(1, length, hv, dv).to(torch.bfloat16)
        q_ref = (qr * torch.rsqrt(qr.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)).to(torch.bfloat16)
        k_ref = (kr * torch.rsqrt(kr.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        torch.mps.synchronize()
        self.assertLessEqual((conv_out.float() - conv_ref.to(torch.bfloat16).float()).abs().max().item(), 2e-2)
        for a, b in [(q, q_ref), (k, k_ref), (v, v_ref)]:
            self.assertLessEqual((a.float() - b.float()).abs().max().item(), 2e-2)

    def test_attn_res_and_moe_swiglu_and_sample_gumbel_parity(self) -> None:
        torch.manual_seed(7)
        rows, q_cnt, h = 32, 2, 1024
        b0 = torch.randn((rows, h), device="mps") * 0.2
        b1 = torch.randn((rows, h), device="mps") * 0.2
        p = torch.randn((rows, h), device="mps") * 0.2
        qry = torch.randn((q_cnt, h), device="mps") * 0.2
        sc = h ** -0.5
        got_ar = mit.attn_res(b0, b1, p, qry, sc)
        st = torch.stack([b0, b1, p], dim=1)
        w = torch.softmax(torch.matmul(st, qry.T) * sc, dim=1)
        ref_ar = torch.matmul(w.transpose(1, 2), st)

        pairs, i_dim, experts = 32, 768, 64
        y = (torch.randn((pairs, 2 * i_dim), device="mps") * 1.5).to(torch.bfloat16)
        idx = torch.tensor([(i * 7) % experts for i in range(pairs)], dtype=torch.int32, device="mps")
        gs = torch.rand((experts,), device="mps") + 0.5
        got_sw = mit.moe_swiglu_scaled(y, expert_indices=idx, global_scales=gs, post_scale=0.5)
        sb = (gs[idx] * 0.5).to(torch.bfloat16).unsqueeze(1)
        g = (y[:, 0::2] * sb).float()
        u = (y[:, 1::2] * sb).float()
        ref_sw = (torch.tanh(g / 7.0) * 7.0 * torch.sigmoid(g) * torch.tanh(u / 7.0) * 7.0).to(torch.bfloat16)

        logits = torch.randn((4, 8192), dtype=torch.float32, device="mps")
        tok1 = mit.sample_gumbel(logits, seed=42, base_pos=17, temperature=0.7)
        tok2 = mit.sample_gumbel(logits, seed=42, base_pos=17, temperature=0.7)
        torch.mps.synchronize()
        self.assertLessEqual((got_ar - ref_ar).abs().max().item(), 1e-4)
        self.assertLessEqual((got_sw.float() - ref_sw.float()).abs().max().item(), 2e-2)
        self.assertTrue(torch.equal(tok1, tok2))


if __name__ == "__main__":
    unittest.main()
