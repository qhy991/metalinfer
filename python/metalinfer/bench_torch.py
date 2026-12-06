"""Paired ABBA benchmarks comparing MetalInfer PyTorch MPS kernels against stock PyTorch MPS.

Usage:
    python -m metalinfer.bench_torch                  # run all PyTorch MPS benchmarks
    python -m metalinfer.bench_torch --op paged_kv_write
    python -m metalinfer.bench_torch --save-dir evidence/receipts

Follows the measurement contract in `doc/measure.md`:
- Correctness parity is verified BEFORE timing.
- Each block runs one candidate arm and one stock PyTorch MPS baseline arm inside
  the same process, alternating AB / BA order across 40 blocks.
- Writes full raw paired samples (JSON) plus a Markdown summary when `--save-dir`
  is given.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Callable, Iterator

import torch
import torch.nn.functional as F

import metalinfer.device as mi_dev
import metalinfer.torch as mit


def _paired_abba_torch(
    name: str,
    shape: str,
    candidate_desc: str,
    baseline_desc: str,
    candidate_fn: Callable[[], object],
    baseline_fn: Callable[[], object],
    parity_fn: Callable[[], str],
    *,
    blocks: int = 40,
    inner: int = 16,
    warmup: int = 6,
) -> dict:
    # 1. Warmup & compile both arms
    for _ in range(warmup):
        candidate_fn()
        baseline_fn()
    torch.mps.synchronize()

    # 2. Mandatory correctness gate before timing
    parity_msg = parity_fn()
    torch.mps.synchronize()

    # 3. Alternating AB / BA timed blocks with explicit MPS sync boundary
    cand_us: list[float] = []
    base_us: list[float] = []
    for blk in range(blocks):
        arms = (True, False) if (blk % 2 == 0) else (False, True)
        for is_cand in arms:
            fn = candidate_fn if is_cand else baseline_fn
            torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(inner):
                fn()
            torch.mps.synchronize()
            t1 = time.perf_counter()
            per_launch_us = (t1 - t0) * 1e6 / inner
            if is_cand:
                cand_us.append(per_launch_us)
            else:
                base_us.append(per_launch_us)

    def _stats(xs: list[float]) -> dict[str, float]:
        return {
            "mean_us": round(statistics.mean(xs), 3),
            "median_us": round(statistics.median(xs), 3),
            "stdev_us": round(statistics.stdev(xs), 3),
            "min_us": round(min(xs), 3),
            "max_us": round(max(xs), 3),
        }

    sc, sb = _stats(cand_us), _stats(base_us)
    diffs = [a - b for a, b in zip(cand_us, base_us)]
    wins = sum(1 for a, b in zip(cand_us, base_us) if a < b)
    sd = statistics.stdev(diffs)
    t_stat = -statistics.mean(diffs) / (sd / math.sqrt(len(diffs))) if sd > 0 else float("inf")
    mean_delta_pct = (sc["mean_us"] - sb["mean_us"]) / sb["mean_us"] * 100.0
    median_delta_pct = (sc["median_us"] - sb["median_us"]) / sb["median_us"] * 100.0

    return {
        "kernel": name,
        "backend": "torch_mps",
        "device": mi_dev.device_name(),
        "architecture": mi_dev.architecture(),
        "os": f"{platform.system()} {platform.mac_ver()[0]}",
        "torch_version": torch.__version__,
        "boundary": (
            f"Host wall time around torch.mps.synchronize() over {inner} queued launches, "
            f"amortized per launch (us); warmup excluded"
        ),
        "shape": shape,
        "candidate": candidate_desc,
        "baseline": baseline_desc,
        "parity": parity_msg,
        "blocks": blocks,
        "inner_repeats": inner,
        "candidate_stats": sc,
        "baseline_stats": sb,
        "wins": wins,
        "mean_delta_pct": round(mean_delta_pct, 2),
        "median_delta_pct": round(median_delta_pct, 2),
        "paired_t": round(t_stat, 2),
        "candidate_us": [round(x, 4) for x in cand_us],
        "baseline_us": [round(x, 4) for x in base_us],
    }


def bench_paged_kv_write(blocks: int) -> dict:
    torch.manual_seed(101)
    num_tokens, num_blocks, blk_sz, hkv, d = 64, 512, 16, 8, 128
    k_cache_c = torch.zeros((num_blocks, blk_sz, hkv, d), dtype=torch.bfloat16, device="mps")
    v_cache_c = torch.zeros((num_blocks, blk_sz, hkv, d), dtype=torch.bfloat16, device="mps")
    k_cache_b = torch.zeros_like(k_cache_c)
    v_cache_b = torch.zeros_like(v_cache_c)
    key = torch.randn((num_tokens, hkv, d), dtype=torch.bfloat16, device="mps")
    val = torch.randn((num_tokens, hkv, d), dtype=torch.bfloat16, device="mps")
    # Distinct slots across the block pool
    slots_list = [(i * 97 + 19) % (num_blocks * blk_sz) for i in range(num_tokens)]
    slot_mapping = torch.tensor(slots_list, dtype=torch.int32, device="mps")
    slot_mapping_i64 = slot_mapping.to(torch.int64)
    torch.mps.synchronize()

    def cand():
        return mit.paged_kv_write(key, val, k_cache_c, v_cache_c, slot_mapping)

    def base():
        blk_idx = torch.div(slot_mapping_i64, blk_sz, rounding_mode="floor")
        blk_off = slot_mapping_i64 % blk_sz
        k_cache_b[blk_idx, blk_off] = key
        v_cache_b[blk_idx, blk_off] = val
        return k_cache_b, v_cache_b

    def parity() -> str:
        k_cache_c.zero_()
        v_cache_c.zero_()
        k_cache_b.zero_()
        v_cache_b.zero_()
        ptr_k0, ptr_v0 = k_cache_c.data_ptr(), v_cache_c.data_ptr()
        cand()
        base()
        torch.mps.synchronize()
        assert k_cache_c.data_ptr() == ptr_k0 and v_cache_c.data_ptr() == ptr_v0
        dk = (k_cache_c - k_cache_b).abs().max().item()
        dv = (v_cache_c - v_cache_b).abs().max().item()
        assert dk == 0.0 and dv == 0.0, f"paged_kv_write parity failed: dk={dk}, dv={dv}"
        return f"PASS (bit-exact max_abs=0.0, in-place data_ptr unchanged)"

    return _paired_abba_torch(
        name="paged_kv_write_vs_torch_mps",
        shape=f"T={num_tokens}, pool={num_blocks}x{blk_sz}, Hkv={hkv}, D={d}, BF16 (in-place)",
        candidate_desc="metalinfer.torch.paged_kv_write (single fused zero-copy in-place Metal scatter)",
        baseline_desc="PyTorch MPS stock (slot div/mod + k_cache[blk, off] = key; v_cache[blk, off] = val)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=40,
    )


def bench_paged_attention_decode(blocks: int) -> dict:
    torch.manual_seed(102)
    bsz, hq, hkv, d, blk_sz, max_blks = 4, 32, 4, 128, 16, 128
    ctx = max_blks * blk_sz  # 2048 tokens per sequence
    num_phys = bsz * max_blks + 64
    scale = d ** -0.5

    q = (torch.randn((bsz, hq, d), dtype=torch.bfloat16, device="mps") * 0.2).contiguous()
    k_cache = (torch.randn((num_phys, blk_sz, hkv, d), dtype=torch.bfloat16, device="mps") * 0.2).contiguous()
    v_cache = (torch.randn((num_phys, blk_sz, hkv, d), dtype=torch.bfloat16, device="mps") * 0.2).contiguous()
    perm = [(i * 37 + 13) % num_phys for i in range(bsz * max_blks)]
    block_table = torch.tensor(perm, dtype=torch.int32, device="mps").reshape(bsz, max_blks)
    block_table_i64 = block_table.to(torch.int64)
    context_lens = torch.tensor([ctx, ctx - 37, ctx - 113, ctx - 5], dtype=torch.int32, device="mps")
    pos = torch.arange(ctx, dtype=torch.int32, device="mps").view(1, 1, 1, ctx)
    valid_mask = pos < context_lens.view(bsz, 1, 1, 1)
    torch.mps.synchronize()

    # Detect whether PyTorch MPS SDPA supports enable_gqa natively
    use_gqa_kwarg = False
    try:
        _kt = k_cache[block_table_i64].reshape(bsz, ctx, hkv, d).permute(0, 2, 1, 3)
        _vt = v_cache[block_table_i64].reshape(bsz, ctx, hkv, d).permute(0, 2, 1, 3)
        _ = F.scaled_dot_product_attention(
            q.unsqueeze(2), _kt, _vt, attn_mask=valid_mask, scale=scale, enable_gqa=True
        )
        torch.mps.synchronize()
        use_gqa_kwarg = True
    except Exception:
        use_gqa_kwarg = False

    def cand():
        return mit.paged_attention_decode(
            q, k_cache, v_cache, block_table, context_lens, scale=scale
        )

    def base():
        kg = k_cache[block_table_i64].reshape(bsz, ctx, hkv, d).permute(0, 2, 1, 3)
        vg = v_cache[block_table_i64].reshape(bsz, ctx, hkv, d).permute(0, 2, 1, 3)
        if use_gqa_kwarg:
            return F.scaled_dot_product_attention(
                q.unsqueeze(2), kg, vg, attn_mask=valid_mask, scale=scale, enable_gqa=True
            ).squeeze(2)
        rep = hq // hkv
        kg = kg.repeat_interleave(rep, dim=1)
        vg = vg.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(
            q.unsqueeze(2), kg, vg, attn_mask=valid_mask, scale=scale
        ).squeeze(2)

    def parity() -> str:
        c = cand()
        b = base()
        torch.mps.synchronize()
        diff = (c.float() - b.float()).abs().max().item()
        assert diff <= 2e-2, f"paged_attention_decode parity failed: max_abs={diff}"
        return f"PASS (max_abs={diff:.6f})"

    gqa_note = "enable_gqa=True" if use_gqa_kwarg else "repeat_interleave"
    return _paired_abba_torch(
        name="paged_attention_decode_vs_torch_mps",
        shape=f"B={bsz}, Hq={hq}, Hkv={hkv}, D={d}, block_size={blk_sz}, ctx={ctx}, BF16",
        candidate_desc="metalinfer.torch.paged_attention_decode (zero-copy direct block-table online-softmax GQA)",
        baseline_desc=f"PyTorch MPS stock (block_table KV gather + permute + F.sdpa {gqa_note})",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=12,
    )


def bench_h3_quantize_bf16_int8_rows(blocks: int) -> dict:
    torch.manual_seed(103)
    rows, width = 1024, 3072
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="mps") * 2.0
    torch.mps.synchronize()

    def cand():
        return mit.h3_quantize_bf16_int8_rows(x)

    def base():
        xf = x.float()
        amax = xf.abs().amax(dim=-1)
        scale = torch.clamp(amax / 127.0, min=1e-12)
        q = torch.clamp(torch.round(xf / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        return q, scale

    def parity() -> str:
        qc, sc = cand()
        qb, sb = base()
        torch.mps.synchronize()
        sd = (sc - sb).abs().max().item()
        qd = (qc.to(torch.int16) - qb.to(torch.int16)).abs().max().item()
        assert sd <= 1e-5 and qd <= 1, f"h3_quant parity failed: sd={sd}, qd={qd}"
        return f"PASS (scale_max_abs={sd:.2e}, int8_max_diff={int(qd)})"

    return _paired_abba_torch(
        name="h3_quantize_bf16_int8_rows_vs_torch_mps",
        shape=f"R={rows}, W={width}, BF16 -> INT8 + FP32 scale",
        candidate_desc="metalinfer.torch.h3_quantize_bf16_int8_rows (single-pass SIMD amax + int8 quant)",
        baseline_desc="PyTorch MPS stock (float + abs + amax + clamp + round + int8 cast)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=24,
    )


def bench_h3_qkv_rope_bf16(blocks: int) -> dict:
    torch.manual_seed(104)
    seq, heads, d = 1024, 24, 128
    half = d // 2
    qkv = torch.randn((seq, 3 * heads * d), dtype=torch.bfloat16, device="mps") * 0.5
    qw = torch.randn((d,), dtype=torch.bfloat16, device="mps") * 0.1 + 1.0
    kw = torch.randn((d,), dtype=torch.bfloat16, device="mps") * 0.1 + 1.0
    ang = torch.randn((seq, half), dtype=torch.float32, device="mps")
    cos = torch.cos(ang).contiguous()
    sin = torch.sin(ang).contiguous()
    torch.mps.synchronize()

    def cand():
        return mit.h3_qkv_rope_bf16(qkv, qw, kw, cos, sin, num_heads=heads)

    def base():
        q, k, v = qkv.view(seq, 3, heads, d).unbind(dim=1)
        qf = q.float()
        kf = k.float()
        qn = qf * torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + 1e-6) * qw.float()
        kn = kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + 1e-6) * kw.float()
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        q0, q1 = qn[..., :half], qn[..., half:]
        k0, k1 = kn[..., :half], kn[..., half:]
        qo = torch.cat([q0 * c - q1 * s, q0 * s + q1 * c], dim=-1).to(torch.bfloat16)
        ko = torch.cat([k0 * c - k1 * s, k0 * s + k1 * c], dim=-1).to(torch.bfloat16)
        return qo, ko, v.contiguous()

    def parity() -> str:
        qc, kc, vc = cand()
        qb, kb, vb = base()
        torch.mps.synchronize()
        dq = (qc.float() - qb.float()).abs().max().item()
        dk = (kc.float() - kb.float()).abs().max().item()
        dv = (vc.float() - vb.float()).abs().max().item()
        assert dq <= 6e-2 and dk <= 6e-2 and dv == 0.0, f"qkv_rope parity failed: {dq}, {dk}, {dv}"
        return f"PASS (q_max={dq:.5f}, k_max={dk:.5f}, v_exact={dv == 0.0})"

    return _paired_abba_torch(
        name="h3_qkv_rope_bf16_vs_torch_mps",
        shape=f"SEQ={seq}, H={heads}, D={d}, BF16",
        candidate_desc="metalinfer.torch.h3_qkv_rope_bf16 (single fused QKV split + Q/K RMSNorm + RoPE)",
        baseline_desc="PyTorch MPS stock (unbind + FP32 RMSNorm + split-half RoPE + cat + BF16 cast)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=16,
    )


def bench_h3_gate_adaln_quantize_int8(blocks: int) -> dict:
    torch.manual_seed(105)
    rows, width, slots = 1024, 3072, 6
    residual = torch.randn((rows, width), dtype=torch.bfloat16, device="mps") * 0.5
    branch = torch.randn((rows, width), dtype=torch.bfloat16, device="mps") * 0.3
    gate_mod = torch.randn((2, slots, width), dtype=torch.bfloat16, device="mps") * 0.2
    norm_mod = torch.randn((2, slots, width), dtype=torch.bfloat16, device="mps") * 0.2
    weight = torch.randn((width,), dtype=torch.bfloat16, device="mps") * 0.1 + 1.0
    row_map = torch.tensor([i % 2 for i in range(rows)], dtype=torch.int32, device="mps")
    row_map_i64 = row_map.to(torch.int64)
    torch.mps.synchronize()

    def cand():
        return mit.h3_gate_adaln_quantize_int8(
            residual, branch, gate_mod, row_map, weight, norm_mod
        )

    def base():
        gate = gate_mod[row_map_i64, 2].float()
        shift = norm_mod[row_map_i64, 3].float()
        sc_m = norm_mod[row_map_i64, 4].float()
        res_bf16 = (residual.float() + gate * branch.float()).to(torch.bfloat16)
        rf = res_bf16.float()
        rms = rf * torch.rsqrt(rf.square().mean(dim=-1, keepdim=True) + 1e-6) * weight.float()
        y = (rms * (1.0 + sc_m) + shift).to(torch.bfloat16).float()
        amax = y.abs().amax(dim=-1)
        scale = torch.clamp(amax / 127.0, min=1e-12)
        q = torch.clamp(torch.round(y / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        return res_bf16, q, scale

    def parity() -> str:
        rc, qc, sc = cand()
        rb, qb, sb = base()
        torch.mps.synchronize()
        dr = (rc.float() - rb.float()).abs().max().item()
        ds = (sc - sb).abs().max().item()
        dq = (qc.to(torch.int16) - qb.to(torch.int16)).abs().max().item()
        assert dr <= 4e-2 and ds <= 2e-3 and dq <= 2, f"gate_adaln_q parity failed: {dr}, {ds}, {dq}"
        return f"PASS (res_max={dr:.5f}, scale_max={ds:.2e}, int8_max_diff={int(dq)})"

    return _paired_abba_torch(
        name="h3_gate_adaln_quantize_int8_vs_torch_mps",
        shape=f"R={rows}, W={width}, SLOTS={slots}, BF16 -> INT8",
        candidate_desc="metalinfer.torch.h3_gate_adaln_quantize_int8 (single fused gate + RMSNorm + AdaLN + INT8 quant)",
        baseline_desc="PyTorch MPS stock (mod gather + gated residual + RMSNorm + AdaLN + per-row INT8 quant)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=20,
    )


def bench_gdn_fused_prep(blocks: int) -> dict:
    torch.manual_seed(106)
    length, hk, hv, dk, dv, taps = 512, 16, 16, 128, 128, 4
    channels = 2 * hk * dk + hv * dv
    x = torch.randn((length, channels), dtype=torch.bfloat16, device="mps") * 0.5
    w = torch.randn((channels, taps), dtype=torch.bfloat16, device="mps") * 0.2
    w_conv = w.float().unsqueeze(1).contiguous()  # (C, 1, S) for F.conv1d
    q_scale = dk ** -0.5
    torch.mps.synchronize()

    def cand():
        return mit.gdn_fused_prep(x, w, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv)

    def base():
        # Causal depthwise conv1d + SiLU + split + L2-norm
        xc = x.float().transpose(0, 1).unsqueeze(0)  # (1, C, T)
        xp = F.pad(xc, (taps - 1, 0))
        conv = F.silu(F.conv1d(xp, w_conv, groups=channels).squeeze(0).transpose(0, 1))
        kd = hk * dk
        q = conv[:, :kd].view(length, hk, dk)
        k = conv[:, kd : 2 * kd].view(length, hk, dk)
        v = conv[:, 2 * kd :].view(length, hv, dv).to(torch.bfloat16)
        q = (q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) * q_scale).to(torch.bfloat16)
        k = (k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        return q, k, v

    def parity() -> str:
        qc, kc, vc = cand()
        qb, kb, vb = base()
        torch.mps.synchronize()
        dq = (qc.float() - qb.float()).abs().max().item()
        dk_d = (kc.float() - kb.float()).abs().max().item()
        dv_d = (vc.float() - vb.float()).abs().max().item()
        assert dq <= 5e-2 and dk_d <= 5e-2 and dv_d <= 5e-2, f"gdn parity failed: {dq}, {dk_d}, {dv_d}"
        return f"PASS (q_max={dq:.5f}, k_max={dk_d:.5f}, v_max={dv_d:.5f})"

    return _paired_abba_torch(
        name="gdn_fused_prep_vs_torch_mps",
        shape=f"T={length}, Hk={hk}, Hv={hv}, Dk={dk}, Dv={dv}, S={taps}, BF16",
        candidate_desc="metalinfer.torch.gdn_fused_prep (single fused causal conv1d + SiLU + split + L2-norm)",
        baseline_desc="PyTorch MPS stock (F.pad + F.conv1d groups=C + F.silu + split + L2-norm)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=16,
    )


def bench_attn_res(blocks: int) -> dict:
    torch.manual_seed(107)
    rows, q_cnt, h = 256, 2, 2048
    b0 = (torch.randn((rows, h), dtype=torch.float32, device="mps") * 0.2).contiguous()
    b1 = (torch.randn((rows, h), dtype=torch.float32, device="mps") * 0.2).contiguous()
    p = (torch.randn((rows, h), dtype=torch.float32, device="mps") * 0.2).contiguous()
    query = (torch.randn((q_cnt, h), dtype=torch.float32, device="mps") * 0.2).contiguous()
    scale = h ** -0.5
    torch.mps.synchronize()

    def cand():
        return mit.attn_res(b0, b1, p, query, scale)

    def base():
        stacked = torch.stack([b0, b1, p], dim=1)  # (R, 3, H)
        logits = torch.matmul(stacked, query.transpose(0, 1)) * scale  # (R, 3, Q)
        w = torch.softmax(logits, dim=1)
        return torch.matmul(w.transpose(1, 2), stacked)  # (R, Q, H)

    def parity() -> str:
        oc = cand()
        ob = base()
        torch.mps.synchronize()
        diff = (oc - ob).abs().max().item()
        assert diff <= 1e-3, f"attn_res parity failed: max_abs={diff}"
        return f"PASS (max_abs={diff:.6f})"

    return _paired_abba_torch(
        name="attn_res_vs_torch_mps",
        shape=f"R={rows}, NS=3, Q={q_cnt}, H={h}, F32",
        candidate_desc="metalinfer.torch.attn_res (single fused two-phase softmax attention-residual mix)",
        baseline_desc="PyTorch MPS stock (stack + matmul + softmax + weighted matmul)",
        candidate_fn=cand,
        baseline_fn=base,
        parity_fn=parity,
        blocks=blocks,
        inner=24,
    )


BENCHMARKS: dict[str, Callable[[int], dict]] = {
    "paged_kv_write": bench_paged_kv_write,
    "paged_attention_decode": bench_paged_attention_decode,
    "h3_quantize_bf16_int8_rows": bench_h3_quantize_bf16_int8_rows,
    "h3_qkv_rope_bf16": bench_h3_qkv_rope_bf16,
    "h3_gate_adaln_quantize_int8": bench_h3_gate_adaln_quantize_int8,
    "gdn_fused_prep": bench_gdn_fused_prep,
    "attn_res": bench_attn_res,
}


@contextlib.contextmanager
def _exclusive_lock(lock_path: Path | None) -> Iterator[None]:
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _render_md(r: dict) -> str:
    sc, sb = r["candidate_stats"], r["baseline_stats"]
    speedup = sb["median_us"] / sc["median_us"] if sc["median_us"] > 0 else 0.0
    return "\n".join(
        [
            f"# {r['kernel']} paired receipt",
            "",
            f"{r['candidate']} against {r['baseline']}.",
            "",
            f"- Device: `{r['architecture']}` ({r['device']}), {r['os']}, PyTorch `{r['torch_version']}` (MPS)",
            f"- Shape: `{r['shape']}`",
            f"- Boundary: {r['boundary']}",
            f"- Blocks: {r['blocks']}, alternating AB and BA order",
            f"- Parity: {r['parity']}",
            "",
            f"Raw samples: `evidence/receipts/{r['kernel']}.json`.",
            "",
            "## Result",
            "",
            "| arm | mean (us) | median (us) | stdev (us) | min (us) | max (us) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| candidate (`metalinfer.torch`) | {sc['mean_us']:.2f} | {sc['median_us']:.2f} | {sc['stdev_us']:.2f} | {sc['min_us']:.2f} | {sc['max_us']:.2f} |",
            f"| baseline (PyTorch MPS stock) | {sb['mean_us']:.2f} | {sb['median_us']:.2f} | {sb['stdev_us']:.2f} | {sb['min_us']:.2f} | {sb['max_us']:.2f} |",
            "",
            f"Candidate wins `{r['wins']}/{r['blocks']}` paired blocks. "
            f"Mean delta is `{r['mean_delta_pct']:+.2f}%`. "
            f"Median delta is `{r['median_delta_pct']:+.2f}%` (`{speedup:.2f}x`). "
            f"Paired `t` is `{r['paired_t']:.2f}` on {r['blocks'] - 1} degrees of freedom.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired ABBA benchmarks: MetalInfer vs stock PyTorch MPS")
    parser.add_argument(
        "--op",
        default="all",
        choices=["all", *BENCHMARKS.keys()],
        help="Benchmark to run (default: all)",
    )
    parser.add_argument("--blocks", type=int, default=40, help="Paired AB/BA blocks (default: 40)")
    parser.add_argument("--save-dir", type=Path, default=None, help="Directory to write JSON/MD receipts")
    parser.add_argument(
        "--lock",
        type=Path,
        default=None,
        help="Optional POSIX lock file to acquire exclusively before timing",
    )
    args = parser.parse_args()

    names = list(BENCHMARKS.keys()) if args.op == "all" else [args.op]
    with _exclusive_lock(args.lock):
        print(f"MetalInfer vs PyTorch MPS {torch.__version__} on {mi_dev.device_name()} ({mi_dev.architecture()})")
        print("-" * 92)
        for name in names:
            res = BENCHMARKS[name](args.blocks)
            sc, sb = res["candidate_stats"], res["baseline_stats"]
            speedup = sb["median_us"] / sc["median_us"] if sc["median_us"] > 0 else 0.0
            print(
                f"{res['kernel']:40s} cand={sc['median_us']:7.2f}us  mps={sb['median_us']:7.2f}us  "
                f"med={res['median_delta_pct']:+6.2f}% ({speedup:.2f}x)  wins={res['wins']}/{res['blocks']}"
            )
            if args.save_dir is not None:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                (args.save_dir / f"{res['kernel']}.json").write_text(
                    json.dumps(res, indent=2) + "\n", encoding="utf-8"
                )
                (args.save_dir / f"{res['kernel']}.md").write_text(
                    _render_md(res), encoding="utf-8"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
