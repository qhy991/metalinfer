// MetalInfer (Apache-2.0): true in-place PagedAttention KV-cache scatter.
// Writes key/value [NUM_TOKENS, HKV, HEAD_DIM] directly into physical pages
// k_cache/v_cache [NUM_BLOCKS, BLOCK_SIZE, HKV, HEAD_DIM] indexed by slot_mapping[token].
// Tokens with slot < 0 are skipped. Requires mutable (in-place) cache bindings
// (supported by Rust native Metal Launcher and PyTorch MPS; not MLX functional DAG).
    const uint d = thread_position_in_grid.x;
    const uint h = thread_position_in_grid.y;
    const uint tok = thread_position_in_grid.z;
    if (d >= uint(HEAD_DIM) || h >= uint(HKV) || tok >= uint(NUM_TOKENS)) return;
    const int slot = slot_mapping[tok];
    if (slot < 0) return;
    const uint block_idx = uint(slot) / uint(BLOCK_SIZE);
    const uint block_off = uint(slot) % uint(BLOCK_SIZE);
    const size_t src = (size_t(tok) * uint(HKV) + h) * uint(HEAD_DIM) + d;
    const size_t dst = ((size_t(block_idx) * uint(BLOCK_SIZE) + block_off) * uint(HKV) + h) * uint(HEAD_DIM) + d;
    k_cache[dst] = key[src];
    v_cache[dst] = value[src];
