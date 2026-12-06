#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== 1. Repo integrity check (shaders, receipts, charts, legal) ==="
python3 -I tools/check_repo.py

echo "=== 2. Power harness hermetic unit tests ==="
python3 -I tools/test_power.py

echo "=== 3. Rust workspace tests (warnings denied) ==="
RUSTFLAGS="-D warnings" cargo test --workspace --quiet

echo "=== 4. Rust GPU correctness gates (15 gates) ==="
cargo build --release -p metalinfer-bench --quiet
for g in packed_residual_rmsnorm causal_depthwise_conv moe_slot_plan_m4          multirow_gemv_bf16 multirow_gemv_qkv3 sample_gumbel_gpu          sample_topkp_collect xattn_verify accept_len          h3_gate_adaln_bf16 h3_qkv_rope_bf16          h3_gate_adaln_quantize_int8 h3_quantize_bf16_int8_rows          paged_kv_write paged_attention_decode; do
  target/release/metalinfer-bench gate "$g"
done

echo "=== 5. Python MLX + PyTorch MPS parity tests ==="
uv run python -m unittest discover -s python/tests -v

echo "=== 6. Quickstart examples (MLX + PyTorch MPS + Rust native) ==="
uv run python examples/python_mlx_quickstart.py
uv run python examples/python_torch_mps_quickstart.py
cargo run --release --example native_quickstart -p metalinfer --quiet

echo "=== 7. Wheel build check ==="
rm -rf /tmp/metalinfer-wheel-check
uv build --wheel --out-dir /tmp/metalinfer-wheel-check

echo "ALL VERIFICATION CHECKS PASSED."
