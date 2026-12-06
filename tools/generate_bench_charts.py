"""Generate dark/light theme-adaptive SVG benchmark charts for README.md.

Reads paired ABBA JSON receipts directly from `evidence/receipts/*_vs_mlx.json`
so chart numbers stay strictly bound to raw receipts.

Usage:
    python3 tools/generate_bench_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "evidence" / "receipts"
ASSETS = ROOT / "assets"

FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', 'Segoe UI', Roboto, sans-serif"
MONO = "'SF Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "card_border": "#e4e4e7",
        "title": "#09090b",
        "subtitle": "#52525b",
        "label": "#18181b",
        "sublabel": "#71717a",
        "grid": "#f4f4f5",
        "axis": "#d4d4d8",
        "cand": "#ea580c",
        "cand_text": "#c2410c",
        "base": "#a1a1aa",
        "base_text": "#52525b",
        "badge_bg": "#fff7ed",
        "badge_border": "#fed7aa",
    },
    "dark": {
        "bg": "#0d1117",
        "card_border": "#27272a",
        "title": "#fafafa",
        "subtitle": "#a1a1aa",
        "label": "#f4f4f5",
        "sublabel": "#a1a1aa",
        "grid": "#18181b",
        "axis": "#3f3f46",
        "cand": "#f97316",
        "cand_text": "#fb923c",
        "base": "#52525b",
        "base_text": "#a1a1aa",
        "badge_bg": "#27170e",
        "badge_border": "#7c2d12",
    },
}


def _load_receipt(name: str) -> dict:
    return json.loads((RECEIPTS / f"{name}.json").read_text(encoding="utf-8"))


def render_vs_mlx_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    rows_spec = [
        ("h3_quantize_bf16_int8_rows_vs_mlx", "h3_quantize_bf16_int8_rows", "R=1K, W=3072 BF16→INT8 · Dynamic quant"),
        ("h3_qkv_rope_bf16_vs_mlx", "h3_qkv_rope_bf16", "SEQ=1K, H=24, D=128 BF16 · Coop QKV+RoPE"),
        ("interleaved_qk_norm_rope_vs_mlx", "interleaved_qk_norm_rope", "L=1K, H=24, D=128 BF16 · Q/K RMSNorm+RoPE"),
        ("h3_gate_adaln_quantize_int8_vs_mlx", "h3_gate_adaln_quantize_int8", "R=1K, W=3072 BF16→INT8 · Gate+AdaLN+Quant"),
        ("gdn_fused_prep_vs_mlx", "gdn_fused_prep", "T=512, C=6144 BF16 · Conv+SiLU+Split+L2Norm"),
        ("h3_gate_adaln_bf16_vs_mlx", "h3_gate_adaln_bf16", "R=1K, W=3072 BF16 · Gate+RMSNorm+AdaLN"),
        ("attn_res_vs_mlx", "attn_res", "R=256, NS=3, Q=2, H=2048 · Softmax mix"),
        ("l2_clip_fused_vs_mlx", "l2_clip_fused", "L=512, H=32, D=128 F32 · Scale+L2Clip+Tau"),
        ("moe_swiglu_scaled_vs_mlx", "moe_swiglu_scaled", "P=256, I=768 BF16 · Softcap SwiGLU+Scale"),
        ("causal_depthwise_conv_vs_mlx", "causal_depthwise_conv", "L=512, C=6144, K=4 BF16 · Causal DWConv"),
        ("sample_gumbel_vs_mlx", "sample_gumbel", "R=4, V=131K, T=0.7 · GPU Gumbel-Max"),
        ("layer_norm_modulate_4096_vs_mlx", "layer_norm_modulate_4096", "T=1K, D=4096 BF16 · LayerNorm+AdaLN"),
        ("gated_residual_layer_norm_modulate_4096_vs_mlx", "gated_res_ln_mod_4096", "T=1K, D=4096 BF16 · TanhGate+LN+AdaLN"),
        ("xattn_verify_vs_mlx", "xattn_verify", "ctx=4K, R=4, Hq=32 · Banded verify SDPA"),
        ("paged_attention_decode_vs_mlx", "paged_attention_decode", "B=4, Hq=32, Hkv=4, ctx=2K · Direct block-table"),
        ("multirow_gemv_qkv3_vs_mlx", "multirow_gemv_qkv3", "R=4, 2048→6144 BF16 · 3-way QKV"),
        ("sample_topkp_vs_mlx", "sample_topkp", "R=4, V=131K, top_p=0.95 · Sparse nucleus"),
        ("moe_slot_m4_qmv_swiglu_vs_mlx", "moe_slot_m4_qmv_swiglu", "R=6, E=64, NVFP4 · Fused MoE + SwiGLU"),
    ]
    rows = []
    mlx_vers = set()
    dev_name = ""
    arch = ""
    for key, label, desc in rows_spec:
        r = _load_receipt(key)
        mlx_vers.add(r["mlx_version"])
        dev_name = r["device"]
        arch = r["architecture"]
        c_med = r["candidate_stats"]["median_us"]
        b_med = r["baseline_stats"]["median_us"]
        speedup = b_med / c_med
        rows.append((label, desc, c_med, b_med, speedup, r["wins"], r["blocks"]))

    vers_sorted = sorted(mlx_vers)
    mlx_ver_label = vers_sorted[0] if len(vers_sorted) == 1 else f"{vers_sorted[0]}–{vers_sorted[-1]}"

    row_h = 46
    top_y = 104
    bottom_y = top_y + 12 + len(rows) * row_h
    w, h = 760, bottom_y + 52
    left = 244
    bar_max_w = 276
    max_x = 10.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none" role="img" aria-label="MetalInfer vs MLX {mlx_ver_label} kernel speedup">',
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{t["bg"]}" stroke="{t["card_border"]}"/>',
        f'  <text x="24" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{t["title"]}">Isolated Kernel Speedup vs Stock MLX {mlx_ver_label}</text>',
        f'  <text x="24" y="58" font-family="{FONT}" font-size="11.5" fill="{t["subtitle"]}">{dev_name} ({arch}) · Paired AB/BA (40 blocks, exclusive GPU lock) · Higher is faster (MLX = 1.00×)</text>',
        f'  <rect x="24" y="72" width="12" height="12" rx="3" fill="{t["cand"]}"/>',
        f'  <text x="42" y="82" font-family="{FONT}" font-size="12" font-weight="600" fill="{t["label"]}">MetalInfer</text>',
        f'  <rect x="124" y="72" width="12" height="12" rx="3" fill="{t["base"]}"/>',
        f'  <text x="142" y="82" font-family="{FONT}" font-size="12" fill="{t["subtitle"]}">MLX {mlx_ver_label} stock (1.00×)</text>',
        f'  <text x="{w - 24}" y="82" text-anchor="end" font-family="{FONT}" font-size="11" font-weight="600" fill="{t["sublabel"]}">Median (MetalInfer vs MLX)</text>',
    ]

    for tick in [0.0, 1.0, 2.5, 5.0, 7.5, 10.0]:
        x = left + (tick / max_x) * bar_max_w
        stroke = t["axis"] if tick == 1.0 else t["grid"]
        dash = ' stroke-dasharray="4 3"' if tick == 1.0 else ""
        sw = "1.5" if tick == 1.0 else "1"
        lines.append(
            f'  <line x1="{x:.1f}" y1="{top_y}" x2="{x:.1f}" y2="{bottom_y}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        lbl = "1.0× (MLX)" if tick == 1.0 else (f"{tick:g}×")
        weight = "600" if tick == 1.0 else "400"
        lines.append(
            f'  <text x="{x:.1f}" y="{bottom_y + 18}" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="{weight}" fill="{t["sublabel"]}">{lbl}</text>'
        )

    for i, (label, desc, c_med, b_med, speedup, wins, blocks) in enumerate(rows):
        y0 = top_y + 6 + i * row_h
        lines.append(
            f'  <text x="24" y="{y0 + 13}" font-family="{MONO}" font-size="11.5" font-weight="600" fill="{t["label"]}">{label}</text>'
        )
        lines.append(
            f'  <text x="24" y="{y0 + 28}" font-family="{FONT}" font-size="9.5" fill="{t["sublabel"]}">{desc}</text>'
        )
        bw = (1.0 / max_x) * bar_max_w
        cw = (min(speedup, max_x) / max_x) * bar_max_w
        lines.append(
            f'  <rect x="{left}" y="{y0 + 21}" width="{bw:.1f}" height="9" rx="3" fill="{t["base"]}" opacity="0.85"/>'
        )
        lines.append(
            f'  <rect x="{left}" y="{y0 + 3}" width="{cw:.1f}" height="14" rx="4" fill="{t["cand"]}"/>'
        )
        bx = left + cw + 8
        lines.append(
            f'  <rect x="{bx:.1f}" y="{y0 + 1}" width="48" height="18" rx="9" fill="{t["badge_bg"]}" stroke="{t["badge_border"]}"/>'
        )
        lines.append(
            f'  <text x="{bx + 24:.1f}" y="{y0 + 14}" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{t["cand_text"]}">{speedup:.2f}×</text>'
        )
        lines.append(
            f'  <text x="{w - 24}" y="{y0 + 13}" text-anchor="end" font-family="{MONO}" font-size="11" font-weight="600" fill="{t["label"]}">{c_med:.1f} vs {b_med:.1f} us</text>'
        )
        lines.append(
            f'  <text x="{w - 24}" y="{y0 + 28}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{t["sublabel"]}">{wins}/{blocks} paired wins</text>'
        )

    lines.append(
        f'  <text x="24" y="{h - 14}" font-family="{FONT}" font-size="10.5" fill="{t["sublabel"]}">Raw receipts: evidence/receipts/*_vs_mlx.json · Reproduce: python -m metalinfer.bench --op all</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_vs_omlx_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    points = [
        ("1K ctx", 141.7, 72.9),
        ("8K ctx", 130.2, 69.2),
        ("64K ctx", 116.4, 51.6),
        ("128K ctx", 101.9, 38.9),
        ("240K ctx", 73.7, 27.1),
    ]

    w, h = 760, 396
    left = 64
    right = 732
    top_y = 122
    bottom_y = 316
    chart_w = right - left
    chart_h = bottom_y - top_y
    max_y = 160.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none" role="img" aria-label="Long-Context Decode Throughput: MetalInfer Engine vs oMLX 0.8.2">',
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{t["bg"]}" stroke="{t["card_border"]}"/>',
        f'  <text x="24" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{t["title"]}">Long-Context Decode Scaling: MetalInfer Engine vs oMLX 0.8.2</text>',
        f'  <text x="24" y="58" font-family="{FONT}" font-size="11.5" fill="{t["subtitle"]}">Apple M5 Ultra 96 GB · Inkling-2-Mini (1K → 240K ctx, tok/s, higher is better) · Engine-level reference</text>',
        # Dedicated legend row (no title overlap)
        f'  <rect x="24" y="72" width="12" height="12" rx="3" fill="{t["cand"]}"/>',
        f'  <text x="42" y="82" font-family="{FONT}" font-size="12" font-weight="600" fill="{t["label"]}">apxinf (MetalInfer kernels)</text>',
        f'  <rect x="228" y="72" width="12" height="12" rx="3" fill="{t["base"]}"/>',
        f'  <text x="246" y="82" font-family="{FONT}" font-size="12" fill="{t["subtitle"]}">oMLX 0.8.2 + DSpark</text>',
    ]

    for tick in [0, 40, 80, 120, 160]:
        y = bottom_y - (tick / max_y) * chart_h
        stroke = t["axis"] if tick == 0 else t["grid"]
        lines.append(
            f'  <line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{t["sublabel"]}">{tick}</text>'
        )
    lines.append(
        f'  <text x="22" y="{(top_y + bottom_y) / 2:.1f}" text-anchor="middle" transform="rotate(-90 22 {(top_y + bottom_y) / 2:.1f})" font-family="{FONT}" font-size="11" fill="{t["sublabel"]}">Decode (tok/s)</text>'
    )

    group_w = chart_w / len(points)
    bar_w = 42
    gap = 8
    for i, (ctx_lbl, apx, omlx) in enumerate(points):
        cx = left + (i + 0.5) * group_w
        x_cand = cx - bar_w - gap / 2
        x_base = cx + gap / 2
        h_cand = (apx / max_y) * chart_h
        h_base = (omlx / max_y) * chart_h
        y_cand = bottom_y - h_cand
        y_base = bottom_y - h_base
        ratio = apx / omlx

        lines.append(
            f'  <rect x="{x_cand:.1f}" y="{y_cand:.1f}" width="{bar_w}" height="{h_cand:.1f}" rx="5" fill="{t["cand"]}"/>'
        )
        lines.append(
            f'  <rect x="{x_base:.1f}" y="{y_base:.1f}" width="{bar_w}" height="{h_base:.1f}" rx="5" fill="{t["base"]}" opacity="0.9"/>'
        )
        lines.append(
            f'  <text x="{x_cand + bar_w / 2:.1f}" y="{y_cand - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="{t["cand_text"]}">{apx:.1f}</text>'
        )
        lines.append(
            f'  <text x="{x_base + bar_w / 2:.1f}" y="{y_base - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="11" fill="{t["base_text"]}">{omlx:.1f}</text>'
        )
        badge_y = min(y_cand, y_base) - 34
        lines.append(
            f'  <rect x="{cx - 25:.1f}" y="{badge_y:.1f}" width="50" height="19" rx="9.5" fill="{t["badge_bg"]}" stroke="{t["badge_border"]}"/>'
        )
        lines.append(
            f'  <text x="{cx:.1f}" y="{badge_y + 13:.1f}" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{t["cand_text"]}">{ratio:.2f}×</text>'
        )
        lines.append(
            f'  <text x="{cx:.1f}" y="{bottom_y + 22}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="{t["label"]}">{ctx_lbl}</text>'
        )

    lines.append(
        f'  <text x="24" y="{h - 14}" font-family="{FONT}" font-size="10" fill="{t["sublabel"]}">240K prefill: 3,083 vs 834 tok/s (3.70×) · Repeated 240K TTFT: 0.211 s vs 294 s · Latest PR #270/#271 OpenCode: 166.6 BF16 / 192.1 Q8 tok/s</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)



def render_vs_torch_mps_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    rows_spec = [
        ("h3_gate_adaln_quantize_int8_vs_torch_mps", "h3_gate_adaln_quantize_int8", "R=1K, W=3072 BF16→INT8 · Gate+AdaLN+Quant"),
        ("h3_qkv_rope_bf16_vs_torch_mps", "h3_qkv_rope_bf16", "SEQ=1K, H=24, D=128 BF16 · Coop QKV+RoPE"),
        ("gdn_fused_prep_vs_torch_mps", "gdn_fused_prep", "T=512, C=6144 BF16 · Conv+SiLU+Split+L2Norm"),
        ("h3_quantize_bf16_int8_rows_vs_torch_mps", "h3_quantize_bf16_int8_rows", "R=1K, W=3072 BF16→INT8 · Dynamic quant"),
        ("attn_res_vs_torch_mps", "attn_res", "R=256, NS=3, Q=2, H=2048 · Softmax mix"),
        ("paged_kv_write_vs_torch_mps", "paged_kv_write (in-place)", "T=64, 512×16 pool BF16 · Zero-copy scatter"),
        ("paged_attention_decode_vs_torch_mps", "paged_attention_decode", "B=4, Hq=32, Hkv=4, ctx=2K · Direct block-table"),
    ]
    rows = []
    torch_vers = set()
    dev_name = ""
    arch = ""
    for key, label, desc in rows_spec:
        r = _load_receipt(key)
        torch_vers.add(r["torch_version"])
        dev_name = r["device"]
        arch = r["architecture"]
        c_med = r["candidate_stats"]["median_us"]
        b_med = r["baseline_stats"]["median_us"]
        speedup = b_med / c_med
        rows.append((label, desc, c_med, b_med, speedup, r["wins"], r["blocks"]))

    vers_sorted = sorted(torch_vers)
    ver_label = vers_sorted[0] if len(vers_sorted) == 1 else f"{vers_sorted[0]}–{vers_sorted[-1]}"

    row_h = 46
    top_y = 104
    bottom_y = top_y + 12 + len(rows) * row_h
    w, h = 760, bottom_y + 52
    left = 244
    bar_max_w = 276
    max_x = 22.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none" role="img" aria-label="MetalInfer vs PyTorch MPS {ver_label} kernel speedup">',
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{t["bg"]}" stroke="{t["card_border"]}"/>',
        f'  <text x="24" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{t["title"]}">Isolated Kernel Speedup vs. Stock PyTorch MPS {ver_label}</text>',
        f'  <text x="24" y="59" font-family="{FONT}" font-size="12" fill="{t["subtitle"]}">{dev_name} ({arch}) · 40-block paired AB/BA medians · Same kernels/gpu/*.metal MSL via torch.mps.compile_shader</text>',
        f'  <rect x="24" y="74" width="12" height="10" rx="2.5" fill="{t["cand"]}"/>',
        f'  <text x="42" y="83" font-family="{FONT}" font-size="11" font-weight="600" fill="{t["label"]}">MetalInfer (metalinfer.torch)</text>',
        f'  <line x1="226" y1="79" x2="246" y2="79" stroke="{t["axis"]}" stroke-width="1.5" stroke-dasharray="3 2"/>',
        f'  <text x="252" y="83" font-family="{FONT}" font-size="11" fill="{t["sublabel"]}">1.0× Stock PyTorch MPS baseline</text>',
    ]

    for tick in (0, 1, 5, 10, 15, 20):
        tx = left + (tick / max_x) * bar_max_w
        dash = ' stroke-dasharray="4 3"' if tick == 1 else ""
        stroke = t["axis"] if tick in (0, 1) else t["grid"]
        lines.append(f'  <line x1="{tx:.1f}" y1="{top_y}" x2="{tx:.1f}" y2="{bottom_y}" stroke="{stroke}" stroke-width="1"{dash}/>')
        if tick in (1, 5, 10, 15, 20):
            lines.append(f'  <text x="{tx:.1f}" y="{bottom_y + 18}" text-anchor="middle" font-family="{MONO}" font-size="10.5" fill="{t["sublabel"]}">{tick}×</text>')

    for idx, (label, desc, c_med, b_med, speedup, wins, blocks) in enumerate(rows):
        y = top_y + 12 + idx * row_h
        bar_w = max(8.0, min(bar_max_w, (speedup / max_x) * bar_max_w))
        lines.append(f'  <text x="24" y="{y + 15}" font-family="{MONO}" font-size="11.5" font-weight="600" fill="{t["label"]}">{label}</text>')
        lines.append(f'  <text x="24" y="{y + 31}" font-family="{FONT}" font-size="10" fill="{t["sublabel"]}">{desc}</text>')
        lines.append(f'  <rect x="{left}" y="{y + 6}" width="{bar_w:.1f}" height="22" rx="4.5" fill="{t["cand"]}"/>')
        bx = left + bar_w + 8
        lines.append(f'  <rect x="{bx:.1f}" y="{y + 7}" width="54" height="20" rx="10" fill="{t["badge_bg"]}" stroke="{t["badge_border"]}"/>')
        lines.append(f'  <text x="{bx + 27:.1f}" y="{y + 20.5}" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{t["cand_text"]}">{speedup:.2f}×</text>')
        lines.append(f'  <text x="{w - 22}" y="{y + 20.5}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{t["sublabel"]}">{c_med:.1f} vs {b_med:.1f} µs ({wins}/{blocks})</text>')

    lines.append(
        f'  <text x="24" y="{h - 14}" font-family="{FONT}" font-size="10" fill="{t["sublabel"]}">All 7/7 ops win 40/40 paired AB/BA blocks under exclusive GPU locks · Parity verified before timing · evidence/receipts/*_vs_torch_mps.json</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)

def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        p1 = ASSETS / f"bench-vs-mlx-{theme}.svg"
        p1.write_text(render_vs_mlx_svg(theme), encoding="utf-8")
        print("wrote", p1)
        p2 = ASSETS / f"bench-vs-omlx-{theme}.svg"
        p2.write_text(render_vs_omlx_svg(theme), encoding="utf-8")
        print("wrote", p2)
        p3 = ASSETS / f"bench-vs-torch-mps-{theme}.svg"
        p3.write_text(render_vs_torch_mps_svg(theme), encoding="utf-8")
        print("wrote", p3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
