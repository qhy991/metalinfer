"""Extract Tier-1 Inkling-2 MSL kernels and headers from an apxinf git revision.

Usage:
    python3 tools/extract_apxinf_inkling2.py <apxinf_repo> <git_rev> <metalinfer_root> [mlx_include_root]

Reads `crates/apxinf-mlx/src/*.rs` from `<git_rev>` via `git show` and writes
static `.h` headers under `kernels/include/` and `.metal` kernel bodies under
`kernels/gpu/`. Exact `&str` const bodies are copied verbatim. Bodies built by
Rust `format!` or `.replace` assembly are reassembled by this tool, mirroring
the apxinf construction.

`[mlx_include_root]` points at an MLX 0.32.4 `include/` tree (containing
`mlx/backend/metal/kernels/steel/`). It is only used to reproduce apxinf's
`build.rs inline_header()` for the NAX full-attention kernel. The other
kernel families need no MLX headers.
"""

import pathlib
import re
import subprocess
import sys


def git_show(repo: pathlib.Path, rev: str, relpath: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), "show", f"{rev}:{relpath}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout


def inline_mlx_header(include_root: pathlib.Path, rel: str) -> str:
    """Reproduce apxinf `build.rs` `inline_header()`: expand quoted includes.

    Reads `include_root/rel`, skips `#pragma once`, and recursively inlines
    every `"..."` include. Angle-bracket includes are left for the Metal
    compiler. Includes already visited are skipped, so diamond includes do
    not duplicate text.
    """
    seen: set[str] = set()
    out: list[str] = []

    def walk(path_rel: str) -> None:
        if path_rel in seen:
            return
        seen.add(path_rel)
        path = include_root / path_rel
        if not path.is_file():
            raise ValueError(f"MLX header not found: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            trimmed = line.strip()
            if trimmed == "#pragma once":
                continue
            if trimmed.startswith("#include"):
                rest = trimmed[len("#include"):].strip()
                if len(rest) >= 2 and rest[0] == '"' and rest[-1] == '"':
                    walk(rest[1:-1])
                    continue
            out.append(line)

    walk(rel)
    return "\n".join(out) + "\n"


def extract_build_attn_res_source(blocks: int, regs: bool) -> str:
    """Reproduce apxinf's `build_attn_res_source(blocks, regs)` format! assembly."""
    srcs = [f"b{i}" for i in range(blocks)] + ["p"]
    ns = len(srcs)
    loads = "\n".join(
        f"        float s{i} = {name}[base + h];" for i, name in enumerate(srcs)
    )
    dots = "\n".join(
        f"        acc[{i} * Q + qi] += s{i} * qv;" for i in range(ns)
    )
    mix = " + ".join(f"w[{i} * Q + qi] * s{i}" for i in range(ns))
    if regs:
        ld = "\n".join(
            f"        sv[{i}][j] = {name}[base + h];" for i, name in enumerate(srcs)
        )
        sreg = "\n".join(f"        float s{i} = sv[{i}][j];" for i in range(ns))
        phase1 = (
            f"    constexpr uint HI = H / TG;\n"
            f"    float sv[NS][HI];\n"
            f"    float qq[Q][HI];\n"
            f"    for (uint j = 0; j < HI; ++j) {{\n"
            f"        uint h = tid + j * TG;\n"
            f"{ld}\n"
            f"        for (uint qi = 0; qi < Q; ++qi) qq[qi][j] = query[qi * H + h];\n"
            f"    }}\n"
            f"    for (uint j = 0; j < HI; ++j) {{\n"
            f"{sreg}\n"
            f"        for (uint qi = 0; qi < Q; ++qi) {{\n"
            f"            float qv = qq[qi][j];\n"
            f"{dots}\n"
            f"        }}\n"
            f"    }}"
        )
        phase2 = (
            f"    for (uint j = 0; j < HI; ++j) {{\n"
            f"        uint h = tid + j * TG;\n"
            f"{sreg}\n"
            f"        for (uint qi = 0; qi < Q; ++qi) {{\n"
            f"            out[((size_t)row * Q + qi) * H + h] = {mix};\n"
            f"        }}\n"
            f"    }}"
        )
    else:
        phase1 = (
            f"    for (uint h = tid; h < H; h += TG) {{\n"
            f"{loads}\n"
            f"        for (uint qi = 0; qi < Q; ++qi) {{\n"
            f"            float qv = query[qi * H + h];\n"
            f"{dots}\n"
            f"        }}\n"
            f"    }}"
        )
        phase2 = (
            f"    for (uint h = tid; h < H; h += TG) {{\n"
            f"{loads}\n"
            f"        for (uint qi = 0; qi < Q; ++qi) {{\n"
            f"            out[((size_t)row * Q + qi) * H + h] = {mix};\n"
            f"        }}\n"
            f"    }}"
        )
    return (
        f"    constexpr uint NS = {ns};\n"
        f"    uint row = threadgroup_position_in_grid.x;\n"
        f"    uint tid = thread_position_in_threadgroup.x;\n"
        f"    uint lane = thread_index_in_simdgroup;\n"
        f"    uint sg = simdgroup_index_in_threadgroup;\n"
        f"    size_t base = (size_t)row * H;\n"
        f"    float acc[NS * Q];\n"
        f"    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;\n"
        f"{phase1}\n"
        f"    threadgroup float red[NS * Q][TG / 32];\n"
        f"    for (uint i = 0; i < NS * Q; ++i) {{\n"
        f"        float v = simd_sum(acc[i]);\n"
        f"        if (lane == 0) red[i][sg] = v;\n"
        f"    }}\n"
        f"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        f"    float w[NS * Q];\n"
        f"    for (uint i = 0; i < NS * Q; ++i) {{\n"
        f"        float t = 0.0f;\n"
        f"        for (uint j = 0; j < TG / 32; ++j) t += red[i][j];\n"
        f"        w[i] = t * scale[0];\n"
        f"    }}\n"
        f"    for (uint qi = 0; qi < Q; ++qi) {{\n"
        f"        float m = -INFINITY;\n"
        f"        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);\n"
        f"        float z = 0.0f;\n"
        f"        for (uint n = 0; n < NS; ++n) {{\n"
        f"            w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);\n"
        f"            z += w[n * Q + qi];\n"
        f"        }}\n"
        f"        for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;\n"
        f"    }}\n"
        f"{phase2}\n"
    )


def extract_const_raw_str(src: str, const_name: str, after: str | None = None) -> str:
    haystack = src
    if after is not None:
        idx = haystack.find(after)
        if idx < 0:
            raise ValueError(f"anchor {after!r} not found")
        haystack = haystack[idx:]
    pat = re.compile(
        rf'const\s+{re.escape(const_name)}\s*:\s*&str\s*=\s*r(#*)"(.*?)"\1;',
        re.DOTALL,
    )
    m = pat.search(haystack)
    if not m:
        raise ValueError(f"const {const_name!r} not found")
    body = m.group(2).lstrip("\n")
    # A greedy match would swallow every later const in the file. Guard that.
    if "const " in body and body.count("\n") > 400:
        raise ValueError(f"const {const_name!r} matched past its closing delimiter")
    return body


def build_slot_m4_lut_header(tile_qmv_header: str) -> str:
    e2m1 = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    out = [tile_qmv_header.rstrip("\n"), "", "constant float2 ET_E2M1B[256] = {"]
    row = []
    for b in range(256):
        lo = e2m1[b & 15]
        hi = e2m1[(b >> 4) & 15]
        fmt = lambda v: "-0.0f" if (v == 0.0 and str(v).startswith("-")) else f"{v:.1f}f"
        row.append(f"  float2({fmt(lo)},{fmt(hi)}),")
        if b % 8 == 7:
            out.append("".join(row))
            row = []
    out.append("};")
    out.append("")
    out.append("constant float ET_E4M3[256] = {")
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if (b & 0x7F) == 0x7F:
            v = 0.0
        elif exp == 0:
            v = sign * float(man) * (2.0 ** -9)
        else:
            v = sign * (1.0 + float(man) / 8.0) * (2.0 ** (exp - 7))
        if v == 0.0 and sign < 0 and (b & 0x7F) != 0x7F:
            row.append("  -0.0f,")
        else:
            row.append(f"  {v:.9e}f,")
        if b % 8 == 7:
            out.append("".join(row))
            row = []
    out.append("};")
    out.append("")
    return "\n".join(out)


def slot_m4_branch_body(c: int, with_swiglu: bool) -> str:
    s: list[str] = []
    s.append(f"      thread U result[{c}][2];\n")
    for j in range(c):
        s.append(f"      result[{j}][0] = 0; result[{j}][1] = 0;\n")
        s.append(
            f"      const device T* xp{j} = x + size_t(XPER == 1 ? (p{j} / TOPK) : p{j}) * IN + simd_lid * VPT;\n"
        )
    s.append("      int k = 0;\n")
    s.append("      constexpr bool ALIGNED = (IN % BLOCK == 0);\n")
    s.append("      const int kend = ALIGNED ? IN : (IN - BLOCK);\n")
    s.append("      for (; k < kend; k += BLOCK) {\n")
    s.append("        for (int row = 0; row < 2; row++) {\n")
    s.append("          auto wl = (const device uint8_t*)(ws + row * INW);\n")
    s.append("          const device auto* sl = sc + row * ING;\n")
    s.append("          U scale_v = (GS == 16) ? ET_E4M3[sl[0]] : et_dequantize_scale<U, GS>(sl[0]);\n")
    s.append("          if constexpr (BITS == 4) {\n")
    s.append("            const device uint32_t* w32 = (const device uint32_t*)wl;\n")
    s.append("            U wv[VPT];\n")
    s.append("            for (int i = 0; i < (VPT / 8); i++) {\n")
    s.append("              const uint32_t pk = w32[i];\n")
    s.append("              const float2 a01 = ET_E2M1B[pk & 255u];\n")
    s.append("              const float2 a23 = ET_E2M1B[(pk >> 8) & 255u];\n")
    s.append("              const float2 a45 = ET_E2M1B[(pk >> 16) & 255u];\n")
    s.append("              const float2 a67 = ET_E2M1B[pk >> 24];\n")
    s.append("              wv[8*i+0] = a01.x; wv[8*i+1] = a01.y; wv[8*i+2] = a23.x; wv[8*i+3] = a23.y;\n")
    s.append("              wv[8*i+4] = a45.x; wv[8*i+5] = a45.y; wv[8*i+6] = a67.x; wv[8*i+7] = a67.y;\n")
    s.append("            }\n")
    for j in range(c):
        s.append(
            f"            {{\n              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp{j};\n"
            f"              U acc = 0;\n"
            f"              for (int i = 0; i < (VPT / 4); i++) {{\n"
            f"                const vec<T, 4> xv = x4[i];\n"
            f"                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);\n"
            f"              }}\n"
            f"              result[{j}][row] += scale_v * acc;\n"
            f"            }}\n"
        )
    s.append("          } else {\n")
    s.append("            U wv[VPT];\n")
    s.append("            for (int i = 0; i < VPT; i++) wv[i] = ET_E4M3[wl[i]];\n")
    for j in range(c):
        s.append(
            f"            {{\n              U acc = 0;\n"
            f"              for (int i = 0; i < VPT; i++) acc += U(xp{j}[i]) * wv[i];\n"
            f"              result[{j}][row] += scale_v * acc;\n"
            f"            }}\n"
        )
    s.append("          }\n")
    s.append("        }\n")
    s.append("        ws += BLOCK * 4 / PF;\n")
    s.append("        sc += BLOCK / GS;\n")
    for j in range(c):
        s.append(f"        xp{j} += BLOCK;\n")
    s.append("      }\n")
    s.append("      if constexpr (!ALIGNED) {\n")
    s.append("        const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);\n")
    s.append("        if (remaining > 0) {\n")
    s.append("          for (int row = 0; row < 2; row++) {\n")
    s.append("            auto wl = (const device uint8_t*)(ws + row * INW);\n")
    s.append("            const device auto* sl = sc + row * ING;\n")
    s.append("            U scale_v = et_dequantize_scale<U, GS>(sl[0]);\n")
    s.append("            if constexpr (BITS == 4) {\n")
    s.append("              const device uint16_t* w16 = (const device uint16_t*)wl;\n")
    s.append("              U wv[VPT];\n")
    s.append("              for (int i = 0; i < (remaining / 4); i++) {\n")
    s.append("                const uint16_t pk = w16[i];\n")
    s.append("                const float2 a01 = ET_E2M1B[pk & 255u];\n")
    s.append("                const float2 a23 = ET_E2M1B[pk >> 8];\n")
    s.append("                wv[4*i+0] = a01.x; wv[4*i+1] = a01.y; wv[4*i+2] = a23.x; wv[4*i+3] = a23.y;\n")
    s.append("              }\n")
    for j in range(c):
        s.append(
            f"              {{\n                U acc = 0;\n"
            f"                for (int i = 0; i < (remaining / 4); i++) {{\n"
            f"                  acc += (U(xp{j}[4*i+0]) * wv[4*i+0] + U(xp{j}[4*i+1]) * wv[4*i+1] + U(xp{j}[4*i+2]) * wv[4*i+2] + U(xp{j}[4*i+3]) * wv[4*i+3]);\n"
            f"                }}\n"
            f"                result[{j}][row] += scale_v * acc;\n"
            f"              }}\n"
        )
    s.append("            } else {\n")
    s.append("              U wv[VPT];\n")
    s.append("              for (int i = 0; i < remaining; i++) wv[i] = EtDequantize<8>{}(wl[i]);\n")
    for j in range(c):
        s.append(
            f"              {{\n                U acc = 0;\n"
            f"                for (int i = 0; i < remaining; i++) acc += U(xp{j}[i]) * wv[i];\n"
            f"                result[{j}][row] += scale_v * acc;\n"
            f"              }}\n"
        )
    s.append("            }\n")
    s.append("          }\n")
    s.append("        }\n")
    s.append("      }\n")
    for j in range(c):
        s.append(
            f"      result[{j}][0] = simd_sum(result[{j}][0]);\n"
            f"      result[{j}][1] = simd_sum(result[{j}][1]);\n"
        )
    if with_swiglu:
        s.append("      if (simd_lid == 0) {\n")
        s.append("#pragma clang fp contract(off)\n")
        s.append("        const float gc = static_cast<float>(gcap[0]);\n")
        s.append("        const float uc = static_cast<float>(ucap[0]);\n")
        s.append(
            "        const T sb = HAS_S ? static_cast<T>(static_cast<float>(gs[e]) * static_cast<float>(c[0])) : static_cast<T>(1);\n"
        )
        for j in range(c):
            s.append(
                f"        {{\n"
                f"          const T yraw_g = static_cast<T>(result[{j}][0]);\n"
                f"          const T yraw_u = static_cast<T>(result[{j}][1]);\n"
                f"          const float g = HAS_S ? static_cast<float>(yraw_g * sb) : static_cast<float>(yraw_g);\n"
                f"          const float u = HAS_S ? static_cast<float>(yraw_u * sb) : static_cast<float>(yraw_u);\n"
                f"          const float a0 = g / gc;\n"
                f"          const float a1 = metal::precise::tanh(a0);\n"
                f"          const float a2 = a1 * gc;\n"
                f"          const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));\n"
                f"          const float sg = (g < 0) ? sy : 1 - sy;\n"
                f"          const float a3 = a2 * sg;\n"
                f"          const float b0 = u / uc;\n"
                f"          const float b1 = metal::precise::tanh(b0);\n"
                f"          const float b2 = b1 * uc;\n"
                f"          const float o = a3 * b2;\n"
                f"          act[size_t(p{j}) * (OUT / 2) + out_row / 2] = static_cast<T>(o);\n"
                f"        }}\n"
            )
        s.append("      }\n")
    else:
        s.append("      if (simd_lid == 0) {\n")
        for j in range(c):
            s.append(f"        device T* yp{j} = y + size_t(p{j}) * OUT + out_row;\n")
            s.append(
                f"        yp{j}[0] = static_cast<T>(result[{j}][0]);\n"
                f"        yp{j}[1] = static_cast<T>(result[{j}][1]);\n"
            )
        s.append("      }\n")
    return "".join(s)


def extract_const_raw_str_or_named(src: str, const_name: str) -> str:
    """Extract a `const NAME: &str = r#"..."#;` body, allowing surrounding text
    such as `pub(crate)` before the declaration."""
    pat = re.compile(
        rf'const\s+{re.escape(const_name)}\s*:\s*&str\s*=\s*r(#*)"(.*?)"\1;',
        re.DOTALL,
    )
    m = pat.search(src)
    if not m:
        raise ValueError(f"const {const_name!r} not found")
    return m.group(2).lstrip("\n")


def extract_fn_raw_format(src: str, fn_name: str) -> str:
    """Extract a `fn name() -> String { format!(r#"..."#, ...) }` body.

    Returns only the raw format template, terminated at the closing `"` of
    the string literal, with doubled braces (`{{`, `}}`) intact. The caller
    `.format(...)`s it with the same substitutions apxinf uses.
    """
    pat = re.compile(
        rf'fn\s+{re.escape(fn_name)}\s*\(\s*\)\s*->\s*String\s*\{{.*?format!\s*\(\s*r(#*)"',
        re.DOTALL,
    )
    m = pat.search(src)
    if not m:
        raise ValueError(f"fn {fn_name!r} not found")
    hashes = m.group(1)
    start = m.end()
    end_lit = '"' + hashes
    end = src.find(end_lit, start)
    if end < 0:
        raise ValueError(f"unterminated raw string in fn {fn_name!r}")
    return src[start:end].lstrip("\n")


def build_slot_m4_qmv_source(with_swiglu: bool) -> str:
    return (
        "    constexpr int PACKS = FAST ? 2 : 1;\n"
        "    constexpr int PF = 32 / BITS;\n"
        "    constexpr int VPT = PF * PACKS;\n"
        "    constexpr int BLOCK = VPT * 32;\n"
        "    constexpr int SSTEP = GS / VPT;\n"
        "    constexpr int INW = IN * 4 / PF;\n"
        "    constexpr int ING = IN / GS;\n"
        "    constexpr int TILES = OUT / 8;\n"
        "    typedef float U;\n\n"
        "    const uint3 tid = threadgroup_position_in_grid;\n"
        "    const int simd_gid = int(simdgroup_index_in_threadgroup);\n"
        "    const int simd_lid = int(thread_index_in_simdgroup);\n"
        "    const int slot = int(tid.y) / TILES;\n"
        "    const int tile = int(tid.y) % TILES;\n"
        "    const uint off5 = uint(slot) * 5u;\n"
        "    const uint e = plan[off5 + 0u];\n"
        "    if (e == 0xFFFFFFFFu) {\n"
        "      return;\n"
        "    }\n"
        "    const uint p0 = plan[off5 + 1u];\n"
        "    const uint p1 = plan[off5 + 2u];\n"
        "    const uint p2 = plan[off5 + 3u];\n"
        "    const uint p3 = plan[off5 + 4u];\n"
        "    const int out_row = tile * 8 + simd_gid * 2;\n\n"
        "    const device uint8_t* ws = (const device uint8_t*)w\n"
        "        + (size_t(e) * OUT + out_row) * INW + simd_lid * PACKS * 4;\n"
        "    const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * ING + simd_lid / SSTEP;\n\n"
        f"    if (p1 == 0xFFFFFFFFu) {{\n{slot_m4_branch_body(1, with_swiglu)}"
        f"    }} else if (p2 == 0xFFFFFFFFu) {{\n{slot_m4_branch_body(2, with_swiglu)}"
        f"    }} else if (p3 == 0xFFFFFFFFu) {{\n{slot_m4_branch_body(3, with_swiglu)}"
        f"    }} else {{\n{slot_m4_branch_body(4, with_swiglu)}    }}\n"
    )


def main() -> int:
    if len(sys.argv) not in (4, 5):
        print(__doc__)
        return 2
    repo = pathlib.Path(sys.argv[1])
    rev = sys.argv[2]
    dest_root = pathlib.Path(sys.argv[3])
    mlx_include = pathlib.Path(sys.argv[4]) if len(sys.argv) == 5 else None
    inc_dir = dest_root / "kernels" / "include"
    gpu_dir = dest_root / "kernels" / "gpu"
    inc_dir.mkdir(parents=True, exist_ok=True)
    gpu_dir.mkdir(parents=True, exist_ok=True)

    moe_rs = git_show(repo, rev, "crates/apxinf-mlx/src/moe_qmv.rs")
    gemv_rs = git_show(repo, rev, "crates/apxinf-mlx/src/exact_gemv.rs")
    attn_rs = git_show(repo, rev, "crates/apxinf-mlx/src/banded_attn.rs")
    loop_rs = git_show(repo, rev, "crates/apxinf-mlx/src/loop_glue.rs")

    # Loop-glue prefill/decode fusion set and attention extras (verbatim consts).
    conv_fused = extract_const_raw_str(loop_rs, "CONVF_SOURCE")
    prefill_dynamic_conv = extract_const_raw_str(loop_rs, "PREFILL_DYNAMIC_CONV_SOURCE")
    prefill_mix_head = extract_const_raw_str(loop_rs, "PREFILL_MIX_HEAD_SOURCE")
    prefill_mix_head_opt = extract_const_raw_str(loop_rs, "PREFILL_MIX_HEAD_OPT_SOURCE")
    prefill_mix_tail = extract_const_raw_str(loop_rs, "PREFILL_MIX_TAIL_SOURCE")
    prefill_mix_tail_rms = extract_const_raw_str(loop_rs, "PREFILL_MIX_TAIL_RMS_SOURCE")
    prefill_gate_out = extract_const_raw_str(loop_rs, "PREFILL_GATE_OUT_SOURCE")
    mix_tail_rms_header = extract_const_raw_str(loop_rs, "PREFILL_MIX_TAIL_RMS_HEADER")
    xattn_xr_probe = extract_const_raw_str(attn_rs, "XATTN_XR_PROBE")
    l2_clip_fused = extract_const_raw_str(loop_rs, "L2_CLIP_SOURCE")
    rms_fused = extract_const_raw_str(loop_rs, "RMS_SOURCE")

    # 1. Headers
    tile_qmv_header = extract_const_raw_str(moe_rs, "TILE_QMV_HEADER")
    gumbel_header = extract_const_raw_str(gemv_rs, "GUMBEL_HEADER")
    argmax_better = extract_const_raw_str(gemv_rs, "ARGMAX_BETTER")
    argmax_combine = extract_const_raw_str(gemv_rs, "ARGMAX_COMBINE")

    headers = {
        "moe_slot_m4_lut.h": build_slot_m4_lut_header(tile_qmv_header),
        "gumbel_splitmix64.h": argmax_better.rstrip("\n") + "\n\n" + gumbel_header.rstrip("\n") + "\n",
        "mix_tail_rms.h": mix_tail_rms_header,
        "limits.h": (
            "template <typename T>\n"
            "struct Limits;\n\n"
            "template <>\n"
            "struct Limits<float> {\n"
            "  static constexpr constant float finite_min = -FLT_MAX;\n"
            "};\n\n"
            "template <>\n"
            "struct Limits<half> {\n"
            "  static constexpr constant half finite_min = -HALF_MAX;\n"
            "};\n"
        ),
    }

    # NAX full attention: inline the MLX 0.32.4 steel headers exactly as
    # apxinf's build.rs inline_header(), then emit NAX_KERNEL_FN + NAX_BODY.
    # Requires an MLX 0.32.4 include/ tree as arg 5.
    nax_body = extract_const_raw_str(attn_rs, "NAX_BODY")
    if mlx_include is not None:
        steel_nax = inline_mlx_header(
            mlx_include, "mlx/backend/metal/kernels/steel/attn/nax.h"
        )
        steel_utils = inline_mlx_header(
            mlx_include, "mlx/backend/metal/kernels/steel/utils.h"
        )
        headers["steel_attn_nax.h"] = steel_nax + steel_utils
        nax_fn = extract_const_raw_str(attn_rs, "NAX_KERNEL_FN")
        # NAX_KERNEL_FN is a bare namespace definition. NAX_BODY is the call
        # site that apxinf splices into the `[[kernel]]` wrapper. Both belong
        # in the shared header so the body file stays a single call site.
        headers["nax_kernel.h"] = nax_fn
        headers["nax_kernel_body.h"] = nax_body
    else:
        print("skip NAX: pass an MLX 0.32.4 include/ root as arg 5")

    # 2. MoE slot_m4 kernels
    slot_plan_m4 = extract_const_raw_str(moe_rs, "SLOT_PLAN_M4_SOURCE")

    # 3. Multirow GEMV & QKV3 & Q8 screen
    multirow_gemv = extract_const_raw_str(gemv_rs, "MULTIROW_GEMV_SOURCE")
    multirow_qkv3 = (
        multirow_gemv.replace(
            "    const device T* matp = mat + size_t(out_row) * matrix_ld;\n",
            "    const device T* matp = mat + size_t(out_row) * matrix_ld;\n"
            "    const int sel = (out_row >= C0 && out_row < C1) ? 1 : ((out_row >= C1 && out_row < C2) ? 2 : 0);\n"
            "    const device T* vecp = vec + size_t(sel) * R * in_vec_size;\n",
        ).replace("vec[r * in_vec_size + bn + tn]", "vecp[r * in_vec_size + bn + tn]")
    )
    # multirow_gemv_router16: multirow body with `matp` forced to `bfloat`
    # (router weight is BF16, vector is F32), TM=1.
    multirow_router16 = multirow_gemv.replace(
        "    const device T* matp = mat + size_t(out_row) * matrix_ld;\n",
        "    const device bfloat* matp = mat + size_t(out_row) * matrix_ld;\n",
        1,
    )

    q8_screen = extract_const_raw_str(gemv_rs, "Q8_SCREEN_SOURCE")
    q8_screen_select = extract_const_raw_str(gemv_rs, "SCREEN_SELECT_SOURCE")

    # 4. Banded / sliding-window verify attention
    xattn_pass1 = extract_const_raw_str(attn_rs, "XATTN_PASS1")
    xattn_pass1_rows = (
        xattn_pass1.replace(
            "    const int r = threadgroup_position_in_grid.y;\n",
            "    const int r = thread_position_in_threadgroup.y / GQA;\n",
            1,
        ).replace(
            "    const int g = thread_position_in_threadgroup.y;\n",
            "    const int g = thread_position_in_threadgroup.y % GQA;\n",
            1,
        )
    )
    xattn_pass2 = extract_const_raw_str(attn_rs, "XATTN_PASS2")
    # metalinfer stores `maxs` in the output dtype (BF16, matching the
    # apxinf backend contract) rather than the F32 that the raw apxinf const
    # assumes. Cast on write and read it as `T` so the two arms agree.
    xattn_pass1_rows = xattn_pass1_rows.replace(
        "      maxs[o_offset * BLOCKS + block_idx] = max_score;\n",
        "      maxs[o_offset * BLOCKS + block_idx] = static_cast<T>(max_score);\n",
        1,
    )
    xattn_pass2 = xattn_pass2.replace(
        "    const device float* mp = maxs + q_offset * BLOCKS;\n",
        "    const device T* mp = maxs + q_offset * BLOCKS;\n",
        1,
    )

    # xattn_pass2_gate: pass2 with the final store replaced by the
    # sigmoid-gate epilogue (same .replace pair apxinf uses).
    _op_decl = "    device T* op = out + q_offset * D + simd_gid * elem_per_thread;\n"
    _old_write = """    if (simd_lid == 0) {
      for (int i = 0; i < elem_per_thread; i++) {
        op[i] = static_cast<T>(o[i]);
      }
    }
"""
    _new_write = """    if (simd_lid == 0) {
      const int hh = q_offset / L;
      const int rr = q_offset - hh * L;
      for (int i = 0; i < elem_per_thread; i++) {
        const int c = hh * D + simd_gid * elem_per_thread + i;
        const float ov = static_cast<float>(static_cast<T>(o[i]));
        const float gv = static_cast<float>(gate[rr * gate_strides[1] + c * gate_strides[2]]);
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
        const float sg = (gv < 0) ? y : 1.0f - y;
        out[rr * (HQ * D) + c] = static_cast<GT>(ov * sg);
      }
    }
"""
    if xattn_pass2.count(_op_decl) != 1 or xattn_pass2.count(_old_write) != 1:
        raise ValueError("xattn_pass2_gate replace anchors not unique")
    xattn_pass2_gate = xattn_pass2.replace(_op_decl, "", 1).replace(_old_write, _new_write, 1)

    # 5. Deterministic GPU Gumbel-Max speculative sampling family
    value_expr = (
        "({ const float _z = x[r * N + i]; metal::isfinite(_z) ? "
        "(_z * inv_t[0] + et_gumbel(meta_u[0], meta_u[1], meta_u[2] + r, i)) : -INFINITY; })"
    )
    sample_gumbel_p1 = (
        "    const uint c = threadgroup_position_in_grid.x;\n"
        "    const uint r = threadgroup_position_in_grid.y;\n"
        "    const uint t = thread_position_in_threadgroup.x;\n"
        "    const uint lane = thread_index_in_simdgroup;\n"
        "    const uint sg = simdgroup_index_in_threadgroup;\n"
        "    threadgroup float sv[32];\n"
        "    threadgroup uint si[32];\n"
        "    float bv = -INFINITY;\n"
        "    uint bi = 0;\n"
        "    const uint base = c * CH;\n"
        "    for (uint k = 0; k < CH / TG; k++) {\n"
        "      const uint i = base + k * TG + t;\n"
        "      if (i < N) {\n"
        f"        float v = {value_expr};\n"
        "        if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }\n"
        "      }\n"
        "    }\n"
        f"{argmax_combine}"
        "    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0) {\n"
        "      bv = lane < TG / 32 ? sv[lane] : -INFINITY;\n"
        "      bi = lane < TG / 32 ? si[lane] : 0;\n"
        f"{argmax_combine}"
        "      if (lane == 0) { pv[r * NC + c] = bv; pi[r * NC + c] = bi; }\n"
        "    }\n"
    )
    argmax_p2 = (
        "    const uint r = threadgroup_position_in_grid.y;\n"
        "    const uint t = thread_position_in_threadgroup.x;\n"
        "    const uint lane = thread_index_in_simdgroup;\n"
        "    const uint sg = simdgroup_index_in_threadgroup;\n"
        "    threadgroup float sv[32];\n"
        "    threadgroup uint si[32];\n"
        "    float bv = -INFINITY;\n"
        "    uint bi = 0;\n"
        "    for (uint c = t; c < NC; c += TG) {\n"
        "      float v = pv[r * NC + c];\n"
        "      uint i = pi[r * NC + c];\n"
        "      if (et_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }\n"
        "    }\n"
        f"{argmax_combine}"
        "    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0) {\n"
        "      bv = lane < TG / 32 ? sv[lane] : -INFINITY;\n"
        "      bi = lane < TG / 32 ? si[lane] : 0;\n"
        f"{argmax_combine}"
        "      if (lane == 0) { out[r] = bi; }\n"
        "    }\n"
    )
    sample_topkp_stats = extract_const_raw_str(gemv_rs, "SRC", after="self.sample_topkp_stats.get_or_init")
    sample_topkp_collect = extract_const_raw_str(gemv_rs, "SRC", after="self.sample_topkp_collect.get_or_init")
    markov_sample_p1 = extract_const_raw_str(gemv_rs, "SRC", after="self.markov_sample_p1.get_or_init")
    markov_sample_p2 = extract_const_raw_str(gemv_rs, "SRC", after="self.markov_sample_p2.get_or_init")
    accept_len = extract_const_raw_str(gemv_rs, "SRC", after="self.accept_len.get_or_init")

    # 6. inkling2 gap kernels: wide GEMV, MoE combine, screen middle/final
    #    arms, prefill residual fusions, and the loopmix family. Bodies
    #    carried as `const ...: &str` are copied verbatim. Bodies assembled by
    #    apxinf with `format!` or `.replace` are reassembled here with the same
    #    pieces.
    wide_gemv = extract_const_raw_str_or_named(gemv_rs, "WIDE_GEMV_SOURCE")
    screen_lstar = extract_const_raw_str_or_named(gemv_rs, "SCREEN_LSTAR_SOURCE")

    moe_combine_sorted = extract_const_raw_str_or_named(moe_rs, "MOE_COMBINE_SORTED_SOURCE")
    moe_combine_rows = extract_const_raw_str_or_named(moe_rs, "MOE_COMBINE_ROWS_SOURCE")

    prefill_residual_rms = extract_const_raw_str_or_named(loop_rs, "PREFILL_RESIDUAL_RMS_SOURCE")
    prefill_residual_out = extract_const_raw_str_or_named(loop_rs, "PREFILL_RESIDUAL_OUT_SOURCE")

    # conv_window concatenates three state rows and x; prefill_static_conv is
    # the static-K causal conv with next-state output. Both are strided.
    conv_window = extract_const_raw_str_or_named(loop_rs, "CONV_WINDOW_SOURCE")
    prefill_static_conv = extract_const_raw_str_or_named(loop_rs, "PREFILL_STATIC_CONV_SOURCE")

    # gather_qmv_tile: TILE_QMV_SOURCE with TILE_QMV_HEADER, plus the
    # swiglu and prefill variants and moe_swiglu_scaled.
    gather_qmv_tile = extract_const_raw_str_or_named(moe_rs, "TILE_QMV_SOURCE")
    # gather_qmv_tile_swiglu: TILE_QMV_SOURCE with the final store replaced by
    # the softcapped SwiGLU epilogue (same .replace pair as apxinf).
    old_yp = "    device T* yp = y + size_t(p) * OUT + out_row;\n"
    old_store = """    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        yp[row] = static_cast<T>(result[row]);
      }
    }
"""
    new_store = """    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
    }
    if (simd_lid < 2) {
#pragma clang fp contract(off)
      const int jj = simd_lid;
      const T yraw_g = static_cast<T>(result[2 * jj]);
      const T yraw_u = static_cast<T>(result[2 * jj + 1]);
      const float gc = static_cast<float>(gcap[0]);
      const float uc = static_cast<float>(ucap[0]);
      float g;
      float u;
      if (HAS_S) {
        const float s13 = static_cast<float>(gs[e]) * static_cast<float>(c[0]);
        const T sb = static_cast<T>(s13);
        const T yg = yraw_g * sb;
        const T yu = yraw_u * sb;
        g = static_cast<float>(yg);
        u = static_cast<float>(yu);
      } else {
        g = static_cast<float>(yraw_g);
        u = static_cast<float>(yraw_u);
      }
      const float a0 = g / gc;
      const float a1 = metal::precise::tanh(a0);
      const float a2 = a1 * gc;
      const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
      const float sg = (g < 0) ? sy : 1 - sy;
      const float a3 = a2 * sg;
      const float b0 = u / uc;
      const float b1 = metal::precise::tanh(b0);
      const float b2 = b1 * uc;
      const float o = a3 * b2;
      act[size_t(p) * (OUT / 2) + out_row / 2 + jj] = static_cast<T>(o);
    }
"""
    if gather_qmv_tile.count(old_yp) != 1 or gather_qmv_tile.count(old_store) != 1:
        raise ValueError("gather_qmv_swiglu replace anchors not unique")
    gather_qmv_swiglu = gather_qmv_tile.replace(old_yp, "").replace(old_store, new_store)
    prefill_moe_swiglu_v4 = extract_const_raw_str_or_named(moe_rs, "PREFILL_MOE_SWIGLU_V4_SOURCE")
    moe_swiglu_scaled = extract_const_raw_str_or_named(moe_rs, "MOE_SWIGLU_SOURCE")

    # markov_argmax pass 1 and 2: SRC consts inside the markov_argmax_prob body.
    markov_argmax_p1 = extract_const_raw_str(gemv_rs, "SRC", after="self.markov_argmax_p1.get_or_init")
    markov_argmax_p2 = extract_const_raw_str(gemv_rs, "SRC", after="self.markov_argmax_p2.get_or_init")

    # loopmix family: gemv_t is a verbatim const; down, down_perm, and
    # gates_mix are `format!` assemblies over LOOPMIX_PAIR_HEAD, the acc slice
    # of gemv_t, LOOPMIX_PAIR_SWAP, and LOOPMIX_ACC_PERM.
    loopmix_gemv_t = extract_const_raw_str_or_named(gemv_rs, "LOOPMIX_GEMV_T_SOURCE")
    loopmix_pair_head = extract_const_raw_str_or_named(gemv_rs, "LOOPMIX_PAIR_HEAD")
    loopmix_pair_swap = extract_const_raw_str_or_named(gemv_rs, "LOOPMIX_PAIR_SWAP")
    loopmix_acc_perm = extract_const_raw_str_or_named(gemv_rs, "LOOPMIX_ACC_PERM")
    acc_start = loopmix_gemv_t.find("    thread float result[TN];")
    acc_end = loopmix_gemv_t.find("    if (thrM == 0) {")
    if acc_start < 0 or acc_end < 0 or acc_end <= acc_start:
        raise ValueError("loopmix acc slice markers not found")
    loopmix_acc_slice = loopmix_gemv_t[acc_start:acc_end]

    # apxinf's loopmix_down_pair_source format! body. `{{`/`}}` are the
    # literal braces of the MSL body; `{LOOPMIX_*}` are substituted.
    loopmix_down_template = (
        "{pair_head}"
        "    const int p = prow / R;\n"
        "    const int r_ = prow - p * R;\n"
        "    const int b = 2 * p + half_;\n"
        "    const int out_col = sg * (SN * TN) + thrN * TN;\n"
        "    const device bfloat* matp = mat + size_t(b) * K * N + out_col;\n"
        "    const device float* vecp = vec + size_t(b * R + r_) * K;\n"
        "{acc_slice}{pair_swap}"
        "    if (half_ == 0 && thrM == 0) {{\n"
        "      device float* outp = out + size_t(prow) * N + out_col;\n"
        "      for (int tn = 0; tn < TN; tn++) {{\n"
        "        float s = 0.0f;\n"
        "        s = s + result[tn];\n"
        "        s = s + partner[lcol + tn];\n"
        "        outp[tn] = static_cast<float>(static_cast<bfloat>(s));\n"
        "      }}\n"
        "    }}\n"
    )
    loopmix_down = loopmix_down_template.format(
        pair_head=loopmix_pair_head,
        acc_slice=loopmix_acc_slice,
        pair_swap=loopmix_pair_swap,
    )
    loopmix_down_perm = (
        loopmix_down.replace(
            "const device bfloat* matp = mat + size_t(b) * K * N + out_col;\n",
            "    const device uint4* pp = (const device uint4*)(mat) + (size_t(b) * (N / 4) + sg) * (K / 64) * 32 + simd_lid;\n",
            1,
        )
        .replace(loopmix_acc_slice, loopmix_acc_perm, 1)
    )

    loopmix_gates_template = (
        "{pair_head}"
        "    const int b = prow / R;\n"
        "    const int jcol = sg * (SN * TN) + thrN * TN;\n"
        "    const int out_col = half_ * HH + jcol;\n"
        "    const device bfloat* matp = mat + size_t(b) * K * N + out_col;\n"
        "    const device float* vecp = vec + size_t(prow) * K;\n"
        "{acc_slice}{pair_swap}"
        "    if (half_ == 0 && thrM == 0) {{\n"
        "#pragma clang fp contract(off)\n"
        "      const int L = int(x_shape[2]);\n"
        "      const int ri = prow - b * R;\n"
        "      const int bi = ri / L;\n"
        "      const int li = ri - bi * L;\n"
        "      for (int tn = 0; tn < TN; tn++) {{\n"
        "        const int ji = jcol + tn;\n"
        "        const float gain = metal::precise::tanh(result[tn]);\n"
        "        const float forget = metal::precise::tanh(partner[lcol + tn]);\n"
        "        const float xv = x[b * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2]) + ji * int(x_strides[3])];\n"
        "        const float mv = msg[b * int(msg_strides[0]) + bi * int(msg_strides[1]) + li * int(msg_strides[2]) + ji * int(msg_strides[3])];\n"
        "        const float a = 1.0f - forget;\n"
        "        const float bx = a * xv;\n"
        "        const float c = gain * mv;\n"
        "        out[size_t(prow) * HH + ji] = bx + c;\n"
        "      }}\n"
        "    }}\n"
    )
    loopmix_gates = loopmix_gates_template.format(
        pair_head=loopmix_pair_head,
        acc_slice=loopmix_acc_slice,
        pair_swap=loopmix_pair_swap,
    )

    # screen_gather: multirow GEMV with the mat-row reads replaced by
    # candidate-indexed reads (same six `.replace` calls apxinf makes).
    gather_gemv = multirow_gemv.replace(
        "    if (out_row >= out_vec_size) return;\n    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;\n    const device T* matp = mat + size_t(out_row) * matrix_ld;\n",
        "    const uint n_cand = min(count[0], uint(out_vec_size));\n    if (out_row >= int(n_cand)) return;\n    const device T* rowp[TM];\n    for (int tm = 0; tm < TM; tm++) {\n      const int slot = min(out_row + tm, int(n_cand) - 1);\n      rowp[tm] = mat + size_t(cand[slot]) * matrix_ld;\n    }\n",
    ).replace(
        "      int mat_offset = 0;\n      for (int tm = 0; tm < TM; tm++) {\n        for (int tn = 0; tn < TN; tn++) {\n          inter[tn] = matp[mat_offset + bn + tn];\n        }",
        "      for (int tm = 0; tm < TM; tm++) {\n        for (int tn = 0; tn < TN; tn++) {\n          inter[tn] = rowp[tm][bn + tn];\n        }",
    ).replace(
        "        mat_offset += matrix_ld;\n      }\n      bn += blockN;",
        "      }\n      bn += blockN;",
    ).replace(
        "          inter[tn] = bn + tn < in_vec_size ? matp[tm * matrix_ld + bn + tn] : T(0);",
        "          inter[tn] = bn + tn < in_vec_size ? rowp[tm][bn + tn] : T(0);",
    )

    # screen_final: `format!` template from screen_final_source(); the
    # ARGMAX_COMBINE piece is inlined by apxinf via the format argument.
    screen_final_template = extract_fn_raw_format(gemv_rs, "screen_final_source")
    screen_final = screen_final_template.format(ARGMAX_COMBINE=argmax_combine)

    kernels = {
        "moe_slot_plan_m4.metal": slot_plan_m4,
        "moe_slot_m4_qmv.metal": build_slot_m4_qmv_source(with_swiglu=False),
        "moe_slot_m4_qmv_swiglu.metal": build_slot_m4_qmv_source(with_swiglu=True),
        "multirow_gemv_bf16.metal": multirow_gemv,
        "multirow_gemv_qkv3.metal": multirow_qkv3,
        "q8_screen_lm_head.metal": q8_screen,
        "q8_screen_select.metal": q8_screen_select,
        "xattn_pass1_rows.metal": xattn_pass1_rows,
        "xattn_pass2.metal": xattn_pass2,
        "sample_gumbel_p1.metal": sample_gumbel_p1,
        "argmax_p2.metal": argmax_p2,
        "sample_topkp_stats.metal": sample_topkp_stats,
        "sample_topkp_collect.metal": sample_topkp_collect,
        "markov_sample_p1.metal": markov_sample_p1,
        "markov_sample_p2.metal": markov_sample_p2,
        "accept_len.metal": accept_len,
        "wide_gemv.metal": wide_gemv,
        "moe_combine_sorted.metal": moe_combine_sorted,
        "moe_combine_rows.metal": moe_combine_rows,
        "screen_lstar.metal": screen_lstar,
        "gather_gemv.metal": gather_gemv,
        "screen_final.metal": screen_final,
        "prefill_residual_rms.metal": prefill_residual_rms,
        "prefill_residual_out.metal": prefill_residual_out,
        "conv_window.metal": conv_window,
        "prefill_static_conv.metal": prefill_static_conv,
        "gather_qmv_tile.metal": gather_qmv_tile,
        "prefill_moe_swiglu_v4.metal": prefill_moe_swiglu_v4,
        "moe_swiglu_scaled.metal": moe_swiglu_scaled,
        "multirow_gemv_router16.metal": multirow_router16,
        "gather_qmv_tile_swiglu.metal": gather_qmv_swiglu,
        "markov_argmax_p1.metal": markov_argmax_p1,
        "markov_argmax_p2.metal": markov_argmax_p2,
        "loopmix_gemv_t.metal": loopmix_gemv_t,
        "loopmix_down.metal": loopmix_down,
        "loopmix_down_perm.metal": loopmix_down_perm,
        "loopmix_gates.metal": loopmix_gates,
        "conv_fused.metal": conv_fused,
        "prefill_dynamic_conv.metal": prefill_dynamic_conv,
        "prefill_mix_head.metal": prefill_mix_head,
        "prefill_mix_head_opt.metal": prefill_mix_head_opt,
        "prefill_mix_tail.metal": prefill_mix_tail,
        "prefill_mix_tail_rms.metal": prefill_mix_tail_rms,
        "prefill_gate_out.metal": prefill_gate_out,
        "l2_clip_fused.metal": l2_clip_fused,
        "rms_fused.metal": rms_fused,
        "xattn_xr_probe.metal": xattn_xr_probe,
        "xattn_pass2_gate.metal": xattn_pass2_gate,
        "attn_res.metal": extract_build_attn_res_source(2, False),
    }

    for name, body in headers.items():
        path = inc_dir / name
        path.write_text(body, encoding="utf-8")
        print(f"header {name} -> {path} ({len(body)} bytes)")

    for name, body in kernels.items():
        path = gpu_dir / name
        path.write_text(body, encoding="utf-8")
        print(f"kernel {name} -> {path} ({len(body)} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
