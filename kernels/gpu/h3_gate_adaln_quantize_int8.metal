// Adapted from h3-metal (MIT), Copyright (c) 2026 Salvatore Sanfilippo; see NOTICE.
// Fused BF16 residual gate + exact 256-way SIMD RMSNorm + AdaLN modulation + dynamic per-row symmetric INT8 quantizer.
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint simdgroup = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= uint(ROWS)) return;

    threadgroup float reductions[256];
    threadgroup bfloat gated_values[WIDTH];
    threadgroup float max_scratch[8];
    const uint base = row_map[row] * uint(SLOTS) * uint(WIDTH);
    const uint row_base = row * uint(WIDTH);
    const float eps_v = eps[0];
    float local_sum = 0.0f;
    for (uint column = tid; column < uint(WIDTH); column += 256u) {
        const uint index = row_base + column;
        const float gate = static_cast<float>(
            gate_modulation[base + uint(GATE_SLOT) * uint(WIDTH) + column]);
        const bfloat gated = static_cast<bfloat>(
            static_cast<float>(residual[index]) +
            static_cast<float>(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        const float value = static_cast<float>(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride >= 32u; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32u) {
        float sum = reductions[tid];
        for (uint stride = 16u; stride; stride >>= 1) {
            const float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0u)
            reductions[0] = rsqrt(sum / float(WIDTH) + eps_v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = reductions[0];
    float local_max = 0.0f;
    for (uint column = tid; column < uint(WIDTH); column += 256u) {
        const float normalized = static_cast<float>(gated_values[column]) * inverse *
            static_cast<float>(weight[column]);
        const float shift = static_cast<float>(
            norm_modulation[base + uint(SHIFT_SLOT) * uint(WIDTH) + column]);
        const float scale = static_cast<float>(
            norm_modulation[base + uint(SCALE_SLOT) * uint(WIDTH) + column]);
        const bfloat value = static_cast<bfloat>(normalized * (1.0f + scale) + shift);
        gated_values[column] = value;
        local_max = max(local_max, fabs(static_cast<float>(value)));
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
    if (tid == 0u) quantized_scales[row] = output_scale;
    for (uint column = tid; column < uint(WIDTH); column += 256u) {
        const int qv = static_cast<int>(rint(static_cast<float>(gated_values[column]) * quantize_scale));
        quantized[row_base + column] = static_cast<int8_t>(clamp(qv, -127, 127));
    }
