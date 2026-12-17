// Dynamic symmetric BF16 to INT8 row quantization with one group per row.
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    if (row >= uint(ROWS)) return;
    threadgroup float maxima[8];
    const size_t start = size_t(row) * WIDTH;
    float local_max = 0.0f;
    for (uint col = tid; col < uint(WIDTH); col += 256) {
        local_max = max(local_max, fabs(float(input[start + col])));
    }
    const float scale = mi_h3_quant_scale(local_max, maxima, thread_index_in_simdgroup,
                                         simdgroup_index_in_threadgroup, scales + row);
    for (uint col = tid; col < uint(WIDTH); col += 256) {
        output[start + col] = mi_h3_quantize(input[start + col], scale);
    }
