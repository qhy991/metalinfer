#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== 1. Repo integrity check (shaders, receipts, charts, legal) ==="
python3 -I tools/check_repo.py
python3 -I tools/test_check_repo.py

echo "=== 2. Power harness hermetic unit tests ==="
python3 -I tools/test_power.py

echo "=== 3. Rust workspace tests (warnings denied) ==="
RUSTFLAGS="-D warnings" cargo test --workspace --quiet

echo "=== 4. Rust GPU correctness gates ==="
cargo build --release -p metalinfer-bench --quiet
target/release/metalinfer-bench gate all

echo "=== 5. Python MLX + PyTorch MPS parity tests ==="
uv run --locked python -m unittest discover -s python/tests -v

echo "=== Optional MLX-LM inference views (synthetic weights) ==="
uv run --isolated --locked --no-dev --extra mlx-lm --python 3.12 python -m unittest discover -s python/tests -p 'test_mlx_lm*.py' -v

echo "=== 6. Quickstart examples (MLX + PyTorch MPS + Rust native) ==="
uv run python examples/python_mlx_quickstart.py
uv run python examples/python_torch_mps_quickstart.py
cargo run --release --example native_quickstart -p metalinfer --quiet

echo "=== 7. Wheel build check ==="
wheel_dir="$(mktemp -d)"
trap 'rm -rf "$wheel_dir"' EXIT
uv build --wheel --out-dir "$wheel_dir"
python3 -I tools/check_wheel.py "$wheel_dir"/*.whl

echo "ALL VERIFICATION CHECKS PASSED."
