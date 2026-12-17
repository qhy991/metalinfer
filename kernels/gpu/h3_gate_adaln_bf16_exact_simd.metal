// H3 residual gating and modulation, with the original 256-way sum tree.
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    if (row >= uint(ROWS)) return;
    threadgroup float sums[256];
    bfloat values[(WIDTH + 255) / 256];
    const size_t start = size_t(row) * WIDTH;
    const size_t mod = size_t(row_map[row]) * SLOTS * WIDTH;
    mi_h3_adaln<WIDTH>(
        residual + start, branch + start, gate_modulation + mod + GATE_SLOT * WIDTH,
        weight, norm_modulation + mod + SHIFT_SLOT * WIDTH, norm_modulation + mod + SCALE_SLOT * WIDTH,
        gated_residual + start, values, sums, eps[0], tid, thread_index_in_simdgroup);
    #pragma unroll
    for (uint i = 0; i < (WIDTH + 255) / 256; ++i) {
        const uint col = tid + i * 256;
        if (col < WIDTH) output[start + col] = values[i];
    }
