#!/usr/bin/env python3
"""Inline a quoted-include MLX Metal header into a standalone include file.

Mirrors apxinf build.rs inline_header(): expands quoted #include directives
recursively, strips #pragma once, dedups, and leaves angle-bracket includes
to the Metal compiler. Extracted sources are untrusted: run with python3 -I.

Usage: inline_mlx_header.py <include_root> <rel_path> <out_file>
"""
import pathlib
import sys


def inline(include_root: pathlib.Path, rel: str) -> str:
    seen: set[str] = set()
    out: list[str] = []

    def walk(path_rel: str) -> None:
        if path_rel in seen:
            return
        seen.add(path_rel)
        path = include_root / path_rel
        if not path.is_file():
            raise ValueError(f"header not found: {path}")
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


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1])
    rel = sys.argv[2]
    out = pathlib.Path(sys.argv[3])
    out.write_text(inline(root, rel), encoding="utf-8")
    print(f"{rel} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
