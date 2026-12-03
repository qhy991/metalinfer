"""Extract a source= keyword string from a named function's first call.

Usage:
    python3 tools/extract_msl_in_function.py <python_file> <function> <dest.metal>

Looks for a call inside <function> that has a keyword argument named
``source`` whose value is a string literal. The target file must parse.
Run with python3 -I.
"""
import ast
import pathlib
import sys


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    src = pathlib.Path(sys.argv[1])
    func_name = sys.argv[2]
    dest = pathlib.Path(sys.argv[3])
    tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Call):
                    continue
                for kw in sub.keywords:
                    if (
                        kw.arg == "source"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                    ):
                        text = kw.value.value
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(text, encoding="utf-8")
                        print(f"{func_name}.source -> {dest} ({len(text)} bytes)")
                        return 0
            print(f"no source= string call in function {func_name}", file=sys.stderr)
            return 1
    print(f"function {func_name} not found", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
