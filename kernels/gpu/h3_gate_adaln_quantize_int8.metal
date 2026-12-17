// H3 residual gating and modulation followed by dynamic row quantization.
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    if (row >= uint(ROWS)) return;
    threadgroup float sums[256];
    threadgroup float maxima[8];
    bfloat values[(WIDTH + 255) / 256];
    const size_t start = size_t(row) * WIDTH;
    const size_t mod = size_t(row_map[row]) * SLOTS * WIDTH;
    mi_h3_adaln<WIDTH>(
        residual + start, branch + start, gate_modulation + mod + GATE_SLOT * WIDTH,
        weight, norm_modulation + mod + SHIFT_SLOT * WIDTH, norm_modulation + mod + SCALE_SLOT * WIDTH,
        gated_residual + start, values, sums, eps[0], tid, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (uint i = 0; i < (WIDTH + 255) / 256; ++i) {
        if (tid + i * 256 < WIDTH) local_max = max(local_max, fabs(float(values[i])));
    }
    const float scale = mi_h3_quant_scale(local_max, maxima, lane, simdgroup_index_in_threadgroup,
                                          quantized_scales + row);
    #pragma unroll
    for (uint i = 0; i < (WIDTH + 255) / 256; ++i) {
        const uint col = tid + i * 256;
        if (col < WIDTH) quantized[start + col] = mi_h3_quantize(values[i], scale);
    }
