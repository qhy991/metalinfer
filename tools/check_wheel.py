"""Compare the packaged Python modules, shaders, headers and NOTICE with this checkout."""
from pathlib import Path
import sys
from zipfile import ZipFile


def main(wheel: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    expected = {"metalinfer/NOTICE": root / "NOTICE"}
    for path in (root / "python" / "metalinfer").rglob("*.py"):
        expected[path.relative_to(root / "python").as_posix()] = path
    expected["metalinfer/_kernels/projections.json"] = root / "kernels/projections.json"
    for lane, pattern in (("gpu", "*.metal"), ("ane", "*.metal"), ("include", "*.h")):
        for path in (root / "kernels" / lane).glob(pattern):
            expected[f"metalinfer/_kernels/{lane}/{path.name}"] = path
    with ZipFile(wheel) as archive:
        for name, path in expected.items():
            if archive.read(name) != path.read_bytes():
                raise SystemExit(f"{name} differs from {path}")
    print(f"Verified {len(expected)} packaged files in {wheel.name}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
