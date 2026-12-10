#!/usr/bin/env python3
"""Extract the Qwen4-35B-A3B-FP8 MSL that EngineTailor's qwen4 engine runs into MetalInfer.

Usage:
    python3 tools/extract_qwen4_engine.py <qwen4_exp_dir> <apxinf_repo> <metalinfer_root> [--check]

`<qwen4_exp_dir>` is EngineTailor's
`enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp`, the vendored oMLX
0.8.2 lane carrying EngineTailor's kernels. Its Python modules are parsed, never
imported: every module-level string constant, and every `.replace()` chain over
one, is evaluated and written verbatim to `kernels/gpu/` or `kernels/include/`.

`<apxinf_repo>` supplies the two headers whose kernels have no engine
counterpart (the MoE router top-k and the GDN decode step), and is checked for
byte identity with the four APXinf-only bodies MetalInfer keeps.

Both are read at the revisions NOTICE names, not from the working trees, so an
uncommitted edit in either checkout cannot make `--check` fail.

`--check` compares the files on disk with what would be written and exits 1 on
any difference, without writing.
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess
import sys

# The revisions NOTICE names for the extracted files.
ENGINE_REVISION = "ec3a1d01e330f15fb0f8fffddf95ce8338d2c6df"
APXINF_REVISION = "b02fb4215484543f05d07831ab2dde37dd94c45a"

# module -> constant -> (kernels subdirectory, file name)
ENGINE_FILES: dict[str, dict[str, tuple[str, str]]] = {
    "fast_decode.py": {
        "_HC_MEGA_NORM_WRITE_SRC": ("gpu", "hc_mega_norm_write.metal"),
        "_HC_MEGA_NORM_NOWRITE_SRC": ("gpu", "hc_mega_norm_nowrite.metal"),
        "_HC_MEGA_DOWN_INJ_SRC": ("gpu", "hc_mega_down_inj.metal"),
        "_HC_MEGA_DOWN_NOINJ_SRC": ("gpu", "hc_mega_down_noinj.metal"),
        "_HC_MEGA_UP_MIX_SRC": ("gpu", "hc_mega_up_mix.metal"),
        "_HC_MEGA_DOWN_Q_INJ_SRC": ("gpu", "hc_mega_down_q_inj.metal"),
        "_HC_MEGA_DOWN_Q_NOINJ_SRC": ("gpu", "hc_mega_down_q_noinj.metal"),
        "_HC_MEGA_UP_Q_MIX_SRC": ("gpu", "hc_mega_up_q_mix.metal"),
    },
    "moe_fused.py": {
        "_HEADER": ("include", "qwen4_mxfp8_moe.h"),
        "_SOURCE": ("gpu", "mxfp8_gather_gate_up_swiglu.metal"),
        "_DOWN_SHARED_COMBINE_SOURCE": ("gpu", "mxfp8_down_shared_combine.metal"),
        "_DOWN_SHARED_W8_COMBINE_SOURCE": ("gpu", "mxfp8_down_shared_w8_combine.metal"),
    },
    "qsa_fast.py": {
        "_INDEX_SCORE_BF16_HEADER": ("include", "qwen4_qsa_index_score.h"),
        "_INDEX_SCORE_BF16_SOURCE": ("gpu", "qsa_decode_index_score.metal"),
        "_SELECT_MASK_KEYS_SOURCE": ("gpu", "qsa_decode_select_mask.metal"),
        "_SDPA_PASS1_UNIT_SOURCE": ("gpu", "qsa_masked_sdpa_pass1.metal"),
        "_SDPA_PASS2_GATE_HEADER": ("include", "qwen4_qsa_sdpa_gate.h"),
        "_SDPA_PASS2_GATE_SOURCE": ("gpu", "qsa_sdpa_pass2_gate.metal"),
    },
    "attn_fused.py": {
        "_PREP_SOURCE": ("gpu", "qsa_prep_qk.metal"),
        "_CHAIN_MACROS": ("include", "qwen4_qsa_dense_chain.h"),
        "_TWO_PASS_CHAINS": ("gpu", "qsa_dense_sdpa_pass1.metal"),
    },
}

# The one header with no engine counterpart: apxinf's indexer scorer is the only
# Qwen4 body that needs the simdgroup matrix types.
APXINF_LITERAL_HEADERS = {
    "qwen4_qsa_indexer.h": "#include <metal_simdgroup_matrix>\n",
}

# apxinf source -> `const NAME: &str` -> header file name
APXINF_HEADERS: dict[str, dict[str, str]] = {
    "moe_decode.rs": {"ROUTER_TOPK_HEADER": "qwen4_moe_router_topk.h"},
    "gdn_decode.rs": {"GDN_DECODE_HEADER": "qwen4_gdn_decode.h"},
}

# Bodies with no engine counterpart, kept from apxinf `crates/apxinf-mlx/native/`.
APXINF_BODIES = [
    "moe_router_softmax_topk.metal",
    "gdn_decode_step.metal",
    "gated_delta_pipelined_16.metal",
    "qsa_indexer_scores.metal",
]


def at_revision(path: pathlib.Path, revision: str) -> bytes:
    """`path`'s bytes at `revision`, from the repository that holds it."""
    top = subprocess.run(
        ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    relative = path.resolve().relative_to(pathlib.Path(top)).as_posix()
    shown = subprocess.run(
        ["git", "-C", top, "show", f"{revision}:{relative}"],
        capture_output=True,
    )
    if shown.returncode != 0:
        detail = shown.stderr.decode("utf-8", "replace").strip()
        raise SystemExit(f"{path}: not readable at {revision}: {detail}")
    return shown.stdout


def string_constants(path: pathlib.Path) -> dict[str, str]:
    """Module-level string constants, resolving names and `.replace()` chains."""

    def value(node: ast.AST) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return constants[node.id]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "replace"
        ):
            return value(node.func.value).replace(*(value(a) for a in node.args))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return value(node.left) + value(node.right)
        raise ValueError(f"unsupported expression: {ast.dump(node)[:80]}")

    constants: dict[str, str] = {}
    source = at_revision(path, ENGINE_REVISION).decode("utf-8")
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            constants[target.id] = value(node.value)
        except (ValueError, KeyError):
            continue
    return constants


def rust_const(path: pathlib.Path, name: str) -> str:
    text = at_revision(path, APXINF_REVISION).decode("utf-8")
    match = re.search(rf'const {name}: &str = r#"(.*?)"#;', text, re.S)
    if match is None:
        raise SystemExit(f"{path}: const {name} not found")
    return match.group(1)


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv[1:]
    if len(args) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    engine, apxinf, root = (pathlib.Path(a).resolve() for a in args)
    kernels = root / "kernels"

    modules = {name: string_constants(engine / name) for name in ENGINE_FILES}

    outputs: dict[pathlib.Path, str] = {}
    for module, mapping in ENGINE_FILES.items():
        for const, (subdir, filename) in mapping.items():
            outputs[kernels / subdir / filename] = modules[module][const]

    # The quantized megakernel header is the BF16 header plus `hc_deq`. Store the
    # sum once so no header text is duplicated on disk.
    base = modules["fast_decode.py"]["_HC_MEGA_HEADER"]
    quant = modules["fast_decode.py"]["_HC_MEGA_QUANT_HEADER"]
    if not quant.startswith(base):
        raise SystemExit("fast_decode.py: _HC_MEGA_QUANT_HEADER no longer extends _HC_MEGA_HEADER")
    outputs[kernels / "include" / "qwen4_hc_mega.h"] = base + quant[len(base) :]

    for module, mapping in APXINF_HEADERS.items():
        for const, filename in mapping.items():
            outputs[kernels / "include" / filename] = rust_const(
                apxinf / "crates" / "apxinf-mlx" / "src" / module, const
            )
    for filename, text in APXINF_LITERAL_HEADERS.items():
        outputs[kernels / "include" / filename] = text

    problems: list[str] = []
    for filename in APXINF_BODIES:
        native = apxinf / "crates" / "apxinf-mlx" / "native" / filename
        path = kernels / "gpu" / filename
        if not path.is_file():
            problems.append(f"{path.name}: missing")
        elif path.read_bytes() != at_revision(native, APXINF_REVISION):
            problems.append(f"{path.name}: differs from apxinf native/{filename}")

    written = 0
    for path, text in sorted(outputs.items()):
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        if check:
            problems.append(f"{path.relative_to(root)}: out of date")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written += 1

    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    if problems:
        print("Qwen4 engine extraction FAILED", file=sys.stderr)
        return 1
    verb = "checked" if check else "written"
    print(
        f"Qwen4 engine extraction OK: {len(outputs)} files {verb}, "
        f"{written} changed, {len(APXINF_BODIES)} apxinf bodies verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
