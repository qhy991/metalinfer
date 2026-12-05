// Adapted from h3-metal (MIT), Copyright (c) 2026 Salvatore Sanfilippo; see NOTICE.
// Dynamic per-row symmetric BF16 -> INT8 quantizer with SIMD max-abs reduction (256 threads/row).
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint simdgroup = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= uint(ROWS)) return;

    threadgroup float max_scratch[8];
    const uint row_base = row * uint(WIDTH);
    float local_max = 0.0f;
    for (uint column = tid; column < uint(WIDTH); column += 256u) {
        local_max = max(local_max, fabs(static_cast<float>(input[row_base + column])));
    }
    float smax = simd_max(local_max);
    if (lane == 0u) max_scratch[simdgroup] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_abs = (lane < 8u) ? max_scratch[lane] : 0.0f;
    max_abs = simd_max(max_abs);
    if (tid == 0u) max_scratch[0] = max_abs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_abs = max_scratch[0];

    const float output_scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
    const float quantize_scale = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0u) scales[row] = output_scale;
    for (uint column = tid; column < uint(WIDTH); column += 256u) {
        const int qv = static_cast<int>(rint(static_cast<float>(input[row_base + column]) * quantize_scale));
        output[row_base + column] = static_cast<int8_t>(clamp(qv, -127, 127));
    }
