"""Extract named triple-quoted MSL string literals from a Python source file.

Usage:
    python3 tools/extract_msl_strings.py <python_file> <dest_dir> NAME...

Writes <dest_dir>/<name>.metal for each NAME found at module level.
Run with python3 -I so the target file's directory is not on sys.path.
"""
import ast
import pathlib
import sys


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    src = pathlib.Path(sys.argv[1])
    dest = pathlib.Path(sys.argv[2])
    wanted = sys.argv[3:]
    tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str
                    ):
                        found[target.id] = node.value.value
    dest.mkdir(parents=True, exist_ok=True)
    status = 0
    for name in wanted:
        if name not in found:
            print(f"missing: {name}", file=sys.stderr)
            status = 1
            continue
        out = dest / f"{name.removeprefix('_').lower()}.metal"
        out.write_text(found[name], encoding="utf-8")
        print(f"{name} -> {out} ({len(found[name])} bytes)")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
